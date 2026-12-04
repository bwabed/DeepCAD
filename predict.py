"""Inference: STEP file -> AAG -> per-face feature class, plus a colored rendering.

    python predict.py part.step --model runs/full.pt --png part.png

Prints the predicted class and its probability for every face. With ``--png``
the part is rendered with one color per class (see :data:`COLORS`).

Rendering uses a tiny software z-buffer rasterizer instead of matplotlib's 3D
axes, because matplotlib sorts whole polygons by depth and produces visible
artefacts (faces shining through each other) on these parts.
"""

import argparse
import os
from collections.abc import Sequence

import matplotlib

matplotlib.use("Agg")  # render to file only, no window
import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.typing import NDArray
from OCP.BRep import BRep_Tool
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Face, TopoDS_Shape

from aag.generate import CLASSES, mesh_shape
from aag.graph import EDGE_DIM, NODE_DIM, build_aag
from aag.model import INSTANCE_THRESHOLD, AAGNetLite, collate, group_instances

# One color per entry of CLASSES (stock = grey).
COLORS: list[str] = [
    "#c8c8c8",  # stock
    "#e6194b",  # through_hole
    "#f58231",  # blind_hole
    "#3cb44b",  # pocket
    "#4363d8",  # through_slot
    "#911eb4",  # step
    "#f032e6",  # cutout
    "#42d4f4",  # chamfer
]

#: Camera direction as (azimuth, elevation) in degrees.
View = Sequence[float]
#: Class index per face, as list or integer array.
Labels = Sequence[int] | NDArray[np.integer]


def read_step(path: str) -> TopoDS_Shape:
    """Load a STEP file.

    Parameters
    ----------
    path : str
        Path of the STEP file.

    Returns
    -------
    TopoDS_Shape
        All roots of the file combined into one shape.

    Raises
    ------
    IOError
        If the file cannot be read.
    """
    reader = STEPControl_Reader()
    if reader.ReadFile(path) != IFSelect_RetDone:
        raise IOError(path)
    reader.TransferRoots()
    return reader.OneShape()


def load_model(path: str) -> AAGNetLite:
    """Rebuild a model from a checkpoint written by ``train.py``.

    Parameters
    ----------
    path : str
        Checkpoint file (``dict(state=..., use_graph=...)``).

    Returns
    -------
    AAGNetLite
        Model on the CPU in eval mode.
    """
    ckpt = torch.load(path, map_location="cpu")
    model = AAGNetLite(
        NODE_DIM,
        EDGE_DIM,
        len(CLASSES),
        dim=ckpt.get("dim", 96),
        layers=ckpt.get("layers", 5),  # checkpoints without the key predate the option and have 5
        use_graph=ckpt["use_graph"],
        instance_head=ckpt.get("instance_head", False),
        emb_dim=ckpt.get("emb_dim", 32),
    )
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model


def predict(
    shape: TopoDS_Shape, model_path: str
) -> tuple[list[TopoDS_Face], NDArray[np.float32]]:
    """Classify every face of a part.

    Parameters
    ----------
    shape : TopoDS_Shape
        The part.
    model_path : str
        Checkpoint written by ``train.py``.

    Returns
    -------
    faces : list of TopoDS_Face
        The faces in graph node order.
    prob : ndarray of float32, shape (n_faces, n_classes)
        Class probabilities per face.
    """
    model = load_model(model_path)
    graph = build_aag(shape)
    batch = collate([graph])
    with torch.no_grad():
        logits = model(
            batch["x"], batch["edge_index"], batch["edge_attr"], batch["batch"]
        )
    return graph["faces"], logits.softmax(-1).numpy()


def predict_instances(
    shape: TopoDS_Shape, model_path: str, threshold: float = INSTANCE_THRESHOLD
) -> tuple[list[TopoDS_Face], NDArray[np.float32], NDArray[np.int64], NDArray[np.int64]]:
    """Classify every face and group the faces into feature instances.

    Parameters
    ----------
    shape : TopoDS_Shape
        The part.
    model_path : str
        Checkpoint with instance head (``train.py`` on data with ``inst``).
    threshold : float, default INSTANCE_THRESHOLD (0.7)
        Mean pair probability above which two clusters are merged.

    Returns
    -------
    faces : list of TopoDS_Face
        The faces in graph node order.
    prob : ndarray of float32, shape (n_faces, n_classes)
        Class probabilities per face.
    inst : ndarray of int64, shape (n_faces,)
        Instance id per face, -1 for stock.
    inst_cls : ndarray of int64, shape (n_instances,)
        Class of every instance (majority of its faces).

    Raises
    ------
    ValueError
        If the checkpoint has no instance head.
    """
    model = load_model(model_path)
    if not model.instance_head:
        raise ValueError(f"{model_path} has no instance head")
    graph = build_aag(shape)
    b = collate([graph])
    with torch.no_grad():
        logits, feat = model(
            b["x"], b["edge_index"], b["edge_attr"], b["batch"], return_features=True
        )
        pair_prob = torch.sigmoid(model.pair_logits(feat, b["pair_index"], b["pair_attr"]))
    prob = logits.softmax(-1).numpy()
    inst, inst_cls = group_instances(
        prob.argmax(-1), b["pair_index"].numpy(), pair_prob.numpy(), threshold,
        edge_index=graph["edge_index"],
    )
    return graph["faces"], prob, inst, inst_cls


# ---------------------------------------------------------------- Rendering


def _mesh(face: TopoDS_Face) -> NDArray[np.float64]:
    """Extract the triangles of an already meshed face.

    Triangles are re-wound for reversed faces so that their winding matches
    the outward normal.

    Parameters
    ----------
    face : TopoDS_Face
        Face with triangulation (see :func:`aag.generate.mesh_shape`).

    Returns
    -------
    ndarray, shape (n_tris, 3, 3)
        Corner coordinates (xyz) of every triangle; empty if the face has no mesh.
    """
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None:
        return np.zeros((0, 3, 3))
    trsf = loc.Transformation()
    nodes = np.array(
        [
            [q.X(), q.Y(), q.Z()]
            for q in (
                tri.Node(i).Transformed(trsf) for i in range(1, tri.NbNodes() + 1)
            )
        ]
    )
    triangles = (
        np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
    )  # 1-based -> 0-based
    if face.Orientation() == TopAbs_REVERSED:
        triangles = triangles[:, [0, 2, 1]]
    return nodes[triangles]


def view_basis(
    view: View,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute the camera axes for a view direction.

    Parameters
    ----------
    view : View
        (azimuth, elevation) in degrees; z is world up.

    Returns
    -------
    d : ndarray, shape (3,)
        Unit vector from the part towards the viewer.
    right, up : ndarray, shape (3,)
        Unit vectors spanning the image plane.
    """
    az, el = np.radians(view)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross([0, 0, 1], d)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    return d, right, up


#: Max. number of candidate pixels processed at once by :func:`rasterize` (memory bound).
RASTER_CHUNK = 4_000_000


def rasterize(
    tris: NDArray[np.float64],
    view: View,
    center: NDArray[np.float64],
    scale: float,
    size: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Z-buffer rasterization of all triangles at once (orthographic, Lambert shading).

    Fully vectorized with numpy, no loop over triangles:

    1. For every triangle and every image row of its bounding box, the
       x-range covered by the triangle is computed from the barycentric
       half-planes (a scanline span, widened by one pixel for safety).
    2. The spans are expanded to candidate pixels; the exact barycentric
       test keeps the covered ones (same test as a per-pixel rasterizer).
    3. Z-buffer: the closest candidate per pixel wins (``np.maximum.at``).

    Spans instead of bounding boxes matter for long thin triangles (large
    panels), whose boxes are mostly empty. Candidates are processed in chunks
    of at most :data:`RASTER_CHUNK` pixels.

    Parameters
    ----------
    tris : ndarray, shape (n, 3, 3)
        Triangles in world coordinates.
    view : View
        (azimuth, elevation) in degrees.
    center : ndarray, shape (3,)
        World point that is mapped to the image center.
    scale : float
        Pixels per model unit.
    size : int
        Image width and height in pixels.

    Returns
    -------
    tri_id : ndarray of int64, shape (size, size)
        Index of the visible triangle per pixel, -1 = background. Row 0 is the
        top of the image.
    shade : ndarray, shape (size, size)
        Brightness per pixel in [0.35, 1] (0 for background).
    """
    d, right, up = view_basis(view)
    light = d + 0.6 * up + 0.3 * right  # light from slightly above/right of the camera
    light /= np.linalg.norm(light)
    rel = tris - center
    q = np.stack([rel @ right, rel @ up], -1) * scale + size / 2  # (n, 3, 2) pixel coords
    z = rel @ d  # (n, 3) depth, larger = closer to the viewer
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(normal, axis=1)
    tri_shade = 0.35 + 0.65 * np.abs(normal @ light) / np.maximum(norm, 1e-300)

    # Barycentric coordinates w0 = a0*X + b0*Y + c0 (same for w1), per triangle.
    (x_0, y_0), (x_1, y_1), (x_2, y_2) = q[:, 0].T, q[:, 1].T, q[:, 2].T
    den = (y_1 - y_2) * (x_0 - x_2) + (x_2 - x_1) * (y_0 - y_2)
    ok = (norm > 1e-12) & (np.abs(den) > 1e-12)
    den = np.where(ok, den, 1.0)
    a0, b0 = (y_1 - y_2) / den, (x_2 - x_1) / den
    a1, b1 = (y_2 - y_0) / den, (x_0 - x_2) / den
    c0, c1 = -a0 * x_2 - b0 * y_2, -a1 * x_2 - b1 * y_2

    a2, b2, c2 = -(a0 + a1), -(b0 + b1), 1 - c0 - c1  # w2 = 1 - w0 - w1

    # Rows of the bounding box, clipped to the image; triangles outside get none.
    lo, hi = q.min(1), q.max(1)
    ok &= (hi >= 0).all(1) & (lo <= size).all(1)
    by0 = np.floor(lo[:, 1]).astype(np.int64).clip(0, size - 1)
    by1 = np.ceil(hi[:, 1]).astype(np.int64).clip(0, size - 1)
    n_rows = np.where(ok, by1 - by0 + 1, 0)

    # 1. Scanline spans: one entry per (triangle, row).
    st = np.repeat(np.arange(len(tris)), n_rows)
    row = by0[st] + np.arange(n_rows.sum()) - np.repeat(np.cumsum(n_rows) - n_rows, n_rows)
    Y = row + 0.5
    xl = np.full(len(st), -np.inf)
    xr = np.full(len(st), np.inf)
    for a, b, c in ((a0, b0, c0), (a1, b1, c1), (a2, b2, c2)):
        # w = a*X + b*Y + c >= 0 is a half-line in X on this row.
        a_, rest = a[st], b[st] * Y + c[st] + 1e-6
        with np.errstate(divide="ignore", invalid="ignore"):
            bound = -rest / a_
        xl = np.where(a_ > 0, np.maximum(xl, bound), xl)
        xr = np.where(a_ < 0, np.minimum(xr, bound), xr)
        empty = (a_ == 0) & (rest < 0)  # edge parallel to the row and row outside
        xr = np.where(empty, -np.inf, xr)
    # Pixel centers px + 0.5 inside [xl, xr], widened by one pixel (exact test follows).
    px0 = np.floor(np.nan_to_num(xl - 0.5, neginf=-1.0, posinf=size)).astype(np.int64)
    px1 = np.ceil(np.nan_to_num(xr - 0.5, neginf=-1.0, posinf=size)).astype(np.int64)
    px0, px1 = px0.clip(0, size - 1), px1.clip(-1, size - 1)
    span = np.maximum(px1 - px0 + 1, 0)
    keep = span > 0
    st, row, px0, span = st[keep], row[keep], px0[keep], span[keep]

    best_z = np.full(size * size, -np.inf)
    best_t = np.full(size * size, -1, dtype=np.int64)
    # Split the spans into chunks with a bounded number of candidate pixels.
    cum = np.cumsum(span)
    cuts = np.unique(
        np.searchsorted(cum, np.arange(RASTER_CHUNK, cum[-1] if len(cum) else 0, RASTER_CHUNK))
    )
    for sl in np.split(np.arange(len(span)), cuts):
        if not len(sl):
            continue
        cnt = span[sl]
        # 2. Expand the spans to pixels and apply the exact barycentric test.
        t = np.repeat(st[sl], cnt)
        py = np.repeat(row[sl], cnt)
        px = np.repeat(px0[sl], cnt) + np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        X, Yp = px + 0.5, py + 0.5
        w0 = a0[t] * X + b0[t] * Yp + c0[t]
        w1 = a1[t] * X + b1[t] * Yp + c1[t]
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        t, w0, w1, w2 = t[inside], w0[inside], w1[inside], w2[inside]
        pix = py[inside] * size + px[inside]
        zz = w0 * z[t, 0] + w1 * z[t, 1] + w2 * z[t, 2]
        # 3. Z-buffer: per-pixel maximum depth, then the triangle that reached it.
        np.maximum.at(best_z, pix, zz)
        win = zz >= best_z[pix]
        best_t[pix[win]] = t[win]

    tri_id = best_t.reshape(size, size)[::-1]  # image rows go top-down, our y axis goes up
    shade = np.where(tri_id >= 0, tri_shade[np.maximum(tri_id, 0)], 0.0)
    return tri_id, shade


def _raster(
    tris: NDArray[np.float64], cols: Sequence[str], view: View, size: int = 520
) -> NDArray[np.float64]:
    """Render triangles with one color each (see :func:`rasterize`).

    Parameters
    ----------
    tris : ndarray, shape (n, 3, 3)
        Triangles in world coordinates.
    cols : sequence of str
        One matplotlib color per triangle.
    view : View
        (azimuth, elevation) in degrees.
    size : int, default 520
        Image width and height in pixels.

    Returns
    -------
    ndarray, shape (size, size, 3)
        RGB image with values in [0, 1], white background.
    """
    _, right, up = view_basis(view)
    points = tris.reshape(-1, 3)
    center = points.mean(0)
    uv = np.stack([(points - center) @ right, (points - center) @ up], 1)
    scale = 0.9 * size / (2 * np.abs(uv).max())  # fit the part into 90 % of the image
    tri_id, shade = rasterize(tris, view, center, scale, size)
    # Convert the color names once per distinct color, not once per triangle.
    names, inverse = np.unique(np.asarray(cols), return_inverse=True)
    rgb = np.array([matplotlib.colors.to_rgb(c) for c in names])[inverse]
    img = np.ones((size, size, 3))
    m = tri_id >= 0
    img[m] = rgb[tri_id[m]] * shade[m, None]
    return img


def render(
    faces: Sequence[TopoDS_Face],
    labels: Labels,
    png: str,
    title: str = "",
    truth: Labels | None = None,
    view: View = (-55, 32),
) -> None:
    """Save a PNG of the part colored by class.

    Parameters
    ----------
    faces : sequence of TopoDS_Face
        Meshed faces of the part.
    labels : Labels
        Predicted class per face.
    png : str
        Output path.
    title : str, default ""
        Figure title.
    truth : Labels, optional
        Ground-truth class per face; if given, shown as a second panel.
    view : View, default (-55, 32)
        (azimuth, elevation) in degrees.
    """
    panels = [("Prediction", labels)] + (
        [("Ground truth", truth)] if truth is not None else []
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.2))
    axes = np.atleast_1d(axes)
    meshes = [_mesh(f) for f in faces]
    tris = np.concatenate(meshes)
    for ax, (name, face_labels) in zip(axes, panels):
        # Every triangle gets the color of the face it belongs to.
        cols = [
            COLORS[label]
            for mesh, label in zip(meshes, face_labels)
            for _ in range(len(mesh))
        ]
        ax.imshow(_raster(tris, cols, view))
        ax.set_axis_off()
        ax.set_title(name)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    fig.legend(
        handles,
        CLASSES,
        loc="lower center",
        ncol=len(CLASSES) if len(panels) > 1 else (len(CLASSES) + 1) // 2,
        fontsize=9,
        frameon=False,
    )
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05 if len(panels) > 1 else 0.09, 1, 1))
    fig.savefig(png, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("step", help="input STEP file")
    ap.add_argument("--model", default="runs/full.pt", help="checkpoint from train.py")
    ap.add_argument("--png", default=None, help="optional output image")
    args = ap.parse_args()

    shape = read_step(args.step)
    mesh_shape(shape)  # needed for rendering
    faces, prob = predict(shape, args.model)
    pred = prob.argmax(-1)
    for i, (label, p) in enumerate(zip(pred, prob.max(-1))):
        print(f"face {i:3d}: {CLASSES[label]:13s} ({p:.2f})")
    if args.png:
        render(faces, pred, args.png, title=os.path.basename(args.step))
