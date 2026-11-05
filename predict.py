"""Inference: STEP file -> AAG -> per-face feature class, plus a colored rendering.

    python predict.py part.step --model runs/full.pt --png part.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location

from aag.generate import CLASSES
from aag.graph import NODE_DIM, EDGE_DIM, build_aag
from aag.model import AAGNetLite, collate

COLORS = ["#c8c8c8", "#e6194b", "#f58231", "#3cb44b", "#4363d8", "#911eb4"]


def read_step(path):
    r = STEPControl_Reader()
    if r.ReadFile(path) != IFSelect_RetDone:
        raise IOError(path)
    r.TransferRoots()
    return r.OneShape()


def predict(shape, model_path):
    ck = torch.load(model_path)
    model = AAGNetLite(NODE_DIM, EDGE_DIM, len(CLASSES), use_graph=ck["use_graph"])
    model.load_state_dict(ck["state"])
    model.eval()
    g = build_aag(shape)
    b = collate([g])
    with torch.no_grad():
        prob = model(b["x"], b["edge_index"], b["edge_attr"], b["batch"]).softmax(-1).numpy()
    return g["faces"], prob


def _mesh(face):
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None:
        return np.zeros((0, 3, 3))
    tr = loc.Transformation()
    P = np.array([[q.X(), q.Y(), q.Z()] for q in (tri.Node(i).Transformed(tr) for i in range(1, tri.NbNodes() + 1))])
    T = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
    if face.Orientation() == TopAbs_REVERSED:
        T = T[:, [0, 2, 1]]
    return P[T]


def _raster(tris, cols, view, size=520):
    """Tiny z-buffer renderer (orthographic, Lambert shading) - avoids matplotlib's depth-sorting artefacts."""
    az, el = np.radians(view)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])   # towards viewer
    right = np.cross([0, 0, 1], d); right /= np.linalg.norm(right)
    up = np.cross(d, right)
    allp = tris.reshape(-1, 3)
    c = allp.mean(0)
    uv = np.stack([(allp - c) @ right, (allp - c) @ up], 1)
    s = 0.9 * size / (2 * np.abs(uv).max())
    img = np.ones((size, size, 3))
    zb = np.full((size, size), -np.inf)
    light = d + 0.6 * up + 0.3 * right
    light /= np.linalg.norm(light)
    for t, col in zip(tris, cols):
        n = np.cross(t[1] - t[0], t[2] - t[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        shade = 0.35 + 0.65 * abs(n @ light)
        q = np.stack([(t - c) @ right, (t - c) @ up], 1) * s + size / 2
        z = (t - c) @ d
        x0, y0 = np.floor(q.min(0)).astype(int).clip(0, size - 1)
        x1, y1 = np.ceil(q.max(0)).astype(int).clip(0, size - 1)
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        den = (q[1, 1] - q[2, 1]) * (q[0, 0] - q[2, 0]) + (q[2, 0] - q[1, 0]) * (q[0, 1] - q[2, 1])
        if abs(den) < 1e-12:
            continue
        w0 = ((q[1, 1] - q[2, 1]) * (X - q[2, 0]) + (q[2, 0] - q[1, 0]) * (Y - q[2, 1])) / den
        w1 = ((q[2, 1] - q[0, 1]) * (X - q[2, 0]) + (q[0, 0] - q[2, 0]) * (Y - q[2, 1])) / den
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        zz = w0 * z[0] + w1 * z[1] + w2 * z[2]
        yy, xx = (Y[m] - .5).astype(int), (X[m] - .5).astype(int)
        zz = zz[m]
        front = zz > zb[yy, xx]
        yy, xx = yy[front], xx[front]
        zb[yy, xx] = zz[front]
        img[yy, xx] = np.asarray(matplotlib.colors.to_rgb(col)) * shade
    return img[::-1]


def render(faces, labels, png, title="", truth=None, view=(-55, 32)):
    panels = [("Prediction", labels)] + ([("Ground truth", truth)] if truth is not None else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.2))
    axes = np.atleast_1d(axes)
    meshes = [_mesh(f) for f in faces]
    for ax, (name, lab) in zip(axes, panels):
        tris = np.concatenate(meshes)
        cols = [COLORS[l] for m, l in zip(meshes, lab) for _ in range(len(m))]
        ax.imshow(_raster(tris, cols, view))
        ax.set_axis_off()
        ax.set_title(name)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    fig.legend(handles, CLASSES, loc="lower center", ncol=len(CLASSES), fontsize=9, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(png, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--model", default="runs/full.pt")
    ap.add_argument("--png", default=None)
    a = ap.parse_args()
    shape = read_step(a.step)
    BRepMesh_IncrementalMesh(shape, 0.2, False, 0.3, True)
    faces, prob = predict(shape, a.model)
    lab = prob.argmax(-1)
    for i, (l, p) in enumerate(zip(lab, prob.max(-1))):
        print(f"face {i:3d}: {CLASSES[l]:13s} ({p:.2f})")
    if a.png:
        render(faces, lab, a.png, title=a.step.split("/")[-1])
