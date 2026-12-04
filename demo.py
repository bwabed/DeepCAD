"""Showcase: one hand-built panel with every feature class, never seen in training.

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

from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec

from aag.generate import (
    CLASSES,
    CLS,
    Tool,
    extrude,
    fillet_vertical_edges,
    label_faces,
    make_box,
    make_cylinder,
    make_polygon_face,
    mesh_shape,
)
from predict import predict, render

# Panel dimensions [mm]
L, W, H = 600, 400, 19


def _prism(points: list[tuple[float, float, float]], vec: tuple[float, float, float]) -> TopoDS_Shape:
    """Extrude the polygon through ``points`` along ``vec``."""
    return extrude(make_polygon_face([gp_Pnt(*p) for p in points]), gp_Vec(*vec))


# Outline operations: labeled stock, therefore not part of TOOLS.
CONTOUR: list[TopoDS_Shape] = [
    fillet_vertical_edges(make_box(250, 360, -1, 350, 410, H + 1), 5),  # notch in back side
    _prism([(545, 405, -1), (605, 345, -1), (610, 410, -1)], (0, 0, H + 2)),  # bevelled corner
]

# (class index, tool body) in cutting order.
_t45 = 1.0  # tan(45 deg)
_t30 = 0.5774  # tan(30 deg)
TOOLS: list[Tool] = [
    # chamfer on the front top edge: 45 deg, upper 8 mm, full length
    (CLS["chamfer"], _prism([(-1, -1, H - 9), (-1, -1, H + 1), (-1, 9 * _t45, H + 1)], (L + 2, 0, 0))),
    # chamfer on the right side from below: 30 deg, full height, part of the length
    (
        CLS["chamfer"],
        _prism([(L + 1, 150, H + 1 / _t30), (L + 1, 150, -1), (L - (H + 1) * _t30, 150, -1)], (0, 150, 0)),
    ),
    (CLS["step"], make_box(-1, -1, H - 8, 20, W + 1, H + 1)),  # rebate along the left edge
    (CLS["through_slot"], make_box(-1, 300, H - 6, L + 1, 308, H + 1)),  # groove
    (CLS["pocket"], fillet_vertical_edges(make_box(80, 60, H - 10, 220, 160, H + 1), 6)),
    (  # L-shaped cutout with milled corners
        CLS["cutout"],
        fillet_vertical_edges(
            _prism(
                [(300, 80, -1), (450, 80, -1), (450, 120, -1), (340, 120, -1), (340, 200, -1), (300, 200, -1)],
                (0, 0, H + 2),
            ),
            4,
        ),
    ),
    (CLS["through_hole"], make_cylinder(520, 100, 8, -1, H + 1)),
    (CLS["blind_hole"], make_cylinder(520, 200, 17.5, H - 12, H + 1)),  # hinge cup
    (  # dowel hole in the front narrow side
        CLS["blind_hole"],
        BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(450, -1, H / 2), gp_Dir(0, 1, 0)), 4, 31).Shape(),
    ),
    (CLS["blind_hole"], make_cylinder(150, 110, 4, H - 16, H - 9)),  # blind hole in pocket floor
]


def build_demo_part() -> tuple[TopoDS_Shape, NDArray[np.int_]]:
    """Cut :data:`CONTOUR` and :data:`TOOLS` from the panel and label the faces.

    Returns
    -------
    part : TopoDS_Shape
        The demo part.
    labels : ndarray of int, shape (n_faces,)
        Ground-truth class index per face.
    """
    part = make_box(0, 0, 0, L, W, H)
    for tool in CONTOUR + [tool for _, tool in TOOLS]:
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
        title=f"Handgebaute Demoplatte – {n_ok}/{len(y)} Flächen korrekt",
    )

    # For gui.py: store the demo part as STEP plus labels (same face order).
    writer = STEPControl_Writer()
    writer.Transfer(part, STEPControl_AsIs)
    writer.Write("examples/demo_part.step")
    np.savez_compressed("examples/demo_part.npz", y=y)
    print("examples/demo_part.step + .npz geschrieben")
