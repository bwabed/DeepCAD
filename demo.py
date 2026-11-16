"""Showcase: one hand-built part with every feature class, never seen in training.

    python demo.py

The part is modelled by hand (not by the random generator), labeled with the
same geometric method as the dataset, and classified with ``runs/full.pt``.
Writes

* ``demo_prediction.png``                    prediction vs. ground truth,
* ``examples/demo_part.step`` + ``.npz``     part and labels for ``gui.py``.
"""

import numpy as np
from numpy.typing import NDArray
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopoDS import TopoDS_Shape

from aag.generate import (
    CLASSES,
    Tool,
    fillet_vertical_edges,
    label_faces,
    make_box,
    make_cylinder,
    mesh_shape,
)
from predict import predict, render

# Stock dimensions [mm]
L, W, H = 120, 80, 40

# (class index, tool body) in cutting order. Indices refer to CLASSES:
# 1 through_hole, 2 blind_hole, 3 pocket, 4 through_slot, 5 step.
TOOLS: list[Tool] = [
    (5, make_box(-1, -1, H - 12, 18, W + 1, H + 1)),  # step along left edge
    (4, make_box(-1, 50, H - 10, L + 1, 62, H + 1)),  # through slot
    (
        3,
        fillet_vertical_edges(make_box(30, 10, H - 15, 65, 40, H + 1), 4),
    ),  # pocket with corner radii
    (1, make_cylinder(85, 25, 6, -1, H + 1)),  # through hole
    (2, make_cylinder(105, 25, 5, H - 18, H + 1)),  # blind hole
    (2, make_cylinder(47, 25, 4, H - 25, H - 14)),  # blind hole in pocket floor
]


def build_demo_part() -> tuple[TopoDS_Shape, NDArray[np.int_]]:
    """Cut all :data:`TOOLS` from the stock box and label the faces.

    Returns
    -------
    part : TopoDS_Shape
        The demo part.
    labels : ndarray of int, shape (n_faces,)
        Ground-truth class index per face.
    """
    part = make_box(0, 0, 0, L, W, H)
    for _, tool in TOOLS:
        part = BRepAlgoAPI_Cut(part, tool).Shape()
    # Reverse order: later features own faces they share with earlier ones.
    labels = np.array(label_faces(part, list(reversed(TOOLS))))
    return part, labels


if __name__ == "__main__":
    part, y = build_demo_part()
    mesh_shape(part)
    faces, prob = predict(part, "runs/full.pt")
    pred = prob.argmax(-1)
    n_ok = int((pred == y).sum())
    print(f"{n_ok}/{len(y)} faces correct")
    for i in np.where(pred != y)[0]:
        print(
            f"  face {i}: true {CLASSES[y[i]]}, predicted {CLASSES[pred[i]]} ({prob[i].max():.2f})"
        )
    render(
        faces,
        pred,
        "demo_prediction.png",
        truth=y,
        title=f"Handgebautes Demoteil – {n_ok}/{len(y)} Flächen korrekt",
    )

    # For gui.py: store the demo part as STEP plus labels (same face order).
    writer = STEPControl_Writer()
    writer.Transfer(part, STEPControl_AsIs)
    writer.Write("examples/demo_part.step")
    np.savez_compressed("examples/demo_part.npz", y=y)
    print("examples/demo_part.step + .npz geschrieben")
