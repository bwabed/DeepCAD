"""Showcase: one hand-built part with every feature class on the top face, never seen in training."""
import numpy as np
import random
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from aag.generate import _box, _cyl, _fillet_vertical, label_faces, CLASSES
from predict import predict, render
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs

L, W, H = 120, 80, 40
part = _box(0, 0, 0, L, W, H)
tools = [
    (5, _box(-1, -1, H - 12, 18, W + 1, H + 1)),                         # step along left edge
    (4, _box(-1, 50, H - 10, L + 1, 62, H + 1)),                         # through slot
    (3, _fillet_vertical(_box(30, 10, H - 15, 65, 40, H + 1), 4)),       # pocket with corner radii
    (1, _cyl(85, 25, 6, -1, H + 1)),                                     # through hole
    (2, _cyl(105, 25, 5, H - 18, H + 1)),                                # blind hole
    (2, _cyl(47, 25, 4, H - 25, H - 14)),                                # blind hole in pocket floor
]
for _, t in tools:
    part = BRepAlgoAPI_Cut(part, t).Shape()
y = np.array(label_faces(part, list(reversed(tools))))
BRepMesh_IncrementalMesh(part, 0.2, False, 0.3, True)
faces, prob = predict(part, "runs/full.pt")
pred = prob.argmax(-1)
print(f"{(pred == y).sum()}/{len(y)} faces correct")
for i in np.where(pred != y)[0]:
    print(f"  face {i}: true {CLASSES[y[i]]}, predicted {CLASSES[pred[i]]} ({prob[i].max():.2f})")
render(faces, pred, "demo_prediction.png", truth=y,
       title=f"Handgebautes Demoteil – {(pred == y).sum()}/{len(y)} Flächen korrekt")

# Für gui.py: Demoteil als STEP plus Labels (gleiche Flächenreihenfolge) ablegen
w = STEPControl_Writer()
w.Transfer(part, STEPControl_AsIs)
w.Write("examples/demo_part.step")
np.savez_compressed("examples/demo_part.npz", y=y)
print("examples/demo_part.step + .npz geschrieben")
