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
from aag.model import AAGNetLite, collate, group_instances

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
        use_graph=ckpt["use_graph"],
        instance_head=ckpt.get("instance_head", False),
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
    shape: TopoDS_Shape, model_path: str, threshold: float = 0.5
) -> tuple[list[TopoDS_Face], NDArray[np.float32], NDArray[np.int64], NDArray[np.int64]]:
    """Classify every face and group the faces into feature instances.

    Parameters
    ----------
    shape : TopoDS_Shape
        The part.
    model_path : str
        Checkpoint with instance head (``train.py`` on data with ``inst``).
    threshold : float, default 0.5
        Pair probability above which two faces are merged.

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
        prob.argmax(-1), b["pair_index"].numpy(), pair_prob.numpy(), threshold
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


#: Covered pixels of a triangle: rows, cols and the three barycentric weights.
PixelHits = tuple[
    NDArray[np.int_],
    NDArray[np.int_],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]


def rasterize_triangle(q: NDArray[np.float64], size: int) -> PixelHits | None:
    """Find the pixels covered by a 2D triangle.

    Parameters
    ----------
    q : ndarray, shape (3, 2)
        Triangle corners in pixel coordinates.
    size : int
        Image width and height.

    Returns
    -------
    PixelHits or None
        ``(rows, cols, w0, w1, w2)`` for all covered pixels, where the w's are
        the barycentric coordinates of the pixel centers (for interpolating
        depth). ``None`` for degenerate triangles.
    """
    # Bounding box of the triangle, clipped to the image.
    x0, y0 = np.floor(q.min(0)).astype(int).clip(0, size - 1)
    x1, y1 = np.ceil(q.max(0)).astype(int).clip(0, size - 1)
    X, Y = np.meshgrid(
        np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5
    )  # pixel centers
    den = (q[1, 1] - q[2, 1]) * (q[0, 0] - q[2, 0]) + (q[2, 0] - q[1, 0]) * (
        q[0, 1] - q[2, 1]
    )
    if abs(den) < 1e-12:
        return None
    w0 = (
        (q[1, 1] - q[2, 1]) * (X - q[2, 0]) + (q[2, 0] - q[1, 0]) * (Y - q[2, 1])
    ) / den
    w1 = (
        (q[2, 1] - q[0, 1]) * (X - q[2, 0]) + (q[0, 0] - q[2, 0]) * (Y - q[2, 1])
    ) / den
    w2 = 1 - w0 - w1
    inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
    rows, cols = (Y[inside] - 0.5).astype(int), (X[inside] - 0.5).astype(int)
    return rows, cols, w0[inside], w1[inside], w2[inside]


def _raster(
    tris: NDArray[np.float64], cols: Sequence[str], view: View, size: int = 520
) -> NDArray[np.float64]:
    """Render triangles with a tiny z-buffer (orthographic, Lambert shading).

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
    d, right, up = view_basis(view)
    points = tris.reshape(-1, 3)
    center = points.mean(0)
    uv = np.stack([(points - center) @ right, (points - center) @ up], 1)
    scale = 0.9 * size / (2 * np.abs(uv).max())  # fit the part into 90 % of the image
    img = np.ones((size, size, 3))
    zbuf = np.full((size, size), -np.inf)  # larger z = closer to the viewer
    light = d + 0.6 * up + 0.3 * right  # light from slightly above/right of the camera
    light /= np.linalg.norm(light)
    for t, col in zip(tris, cols):
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        shade = 0.35 + 0.65 * abs(n @ light)  # ambient + two-sided diffuse
        q = np.stack([(t - center) @ right, (t - center) @ up], 1) * scale + size / 2
        z = (t - center) @ d
        hit = rasterize_triangle(q, size)
        if hit is None:
            continue
        yy, xx, w0, w1, w2 = hit
        zz = w0 * z[0] + w1 * z[1] + w2 * z[2]
        front = zz > zbuf[yy, xx]  # depth test
        yy, xx = yy[front], xx[front]
        zbuf[yy, xx] = zz[front]
        img[yy, xx] = np.asarray(matplotlib.colors.to_rgb(col)) * shade
    return img[::-1]  # image rows go top-down, our y axis goes up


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
