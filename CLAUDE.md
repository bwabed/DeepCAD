# CLAUDE.md – AAG + GNN Feature Recognition (Semesterarbeit)

Antworte auf Deutsch. Gemeinsame Semesterarbeit von Dimitri und einem Kollegen zu Machining Feature Recognition auf CAD-Modellen mit Attributed Adjacency Graphs (AAG) und Graph Neural Networks.

## Stand

Funktionierender End-to-End-Prototyp für **semantische Segmentierung** (eine Feature-Klasse pro B-Rep-Fläche):
STEP → B-Rep (OpenCascade) → AAG → GNN → Klasse pro Fläche. Ursprünglich in einer Cloud-Sitzung gebaut, dann hierher kopiert. Nicht unter Git-Versionierung (noch kein Repo).

Klassen (`aag/generate.py: CLASSES`): stock, through_hole, blind_hole, pocket, through_slot, step.

## Dateien

- `aag/generate.py` – synthetischer Datensatz im MFCAD-Stil. Quader-Rohteil, 1–5 Features auf zufälligen der 6 Seiten. Tasche mit 50 % verrundeten Ecken. Label pro Fläche: Testpunkt (Schwerpunkt des grössten Netzdreiecks, **auf die Fläche zurückprojiziert**) liegt auf welchem Werkzeugkörper (Abstand < 1e-3)? Werkzeuge in umgekehrter Reihenfolge geprüft, spätere Features gewinnen.
- `aag/graph.py` – B-Rep → AAG. Knoten = Flächen, Kanten = gemeinsame B-Rep-Kanten (beidseitig gespeichert, Nahtkanten übersprungen).
  - Knotenattribute (NODE_DIM=10, bewusst lageinvariant): Flächentyp one-hot (Ebene, Zylinder, Kegel, Kugel, Torus, sonst), log(Fläche/Gesamtfläche), Flächenanteil, Anzahl innerer Loops, Zylinderradius/√Gesamtfläche.
  - Kantenattribute (EDGE_DIM=9): konvex/konkav/glatt, Kurventyp (Linie, Kreis, sonst), log. Länge, cos/sin des Normalenwinkels.
  - Konvexität: Tangente der Kante so orientiert wie in Fläche 1, `(n1 × n2) · t > 0` → konvex; Winkel < 2° → glatt. Verifiziert: Quader alle konvex, Taschenrand konvex, Taschenboden/-wände konkav.
- `aag/model.py` – `AAGNetLite` in reinem PyTorch (kein PyG/DGL). Edge-conditioned Message Passing, 5 Layer, dim 96, Mean+Max-Aggregation, Residual + LayerNorm, globaler Mean-Readout an jeden Knoten angehängt. `collate()` batcht Graphen wie PyG.
- `build_dataset.py` – erzeugt N Teile parallel nach `data/graphs/*.npz` (x, edge_index, edge_attr, y), jedes 50. Teil zusätzlich als STEP nach `data/step/`.
- `train.py` – Split nach Bauteil 80/10/10 (Seed 0), gewichtete CE (√ inverse Häufigkeit), AdamW + OneCycle. Metriken: Face-Accuracy, mIoU, Anteil fehlerfreier Teile. Flags `--no_graph`, `--drop_convexity` für Ablationen.
- `predict.py` – STEP laden, Vorhersage, Rendering mit eigenem kleinem Z-Buffer-Rasterizer (matplotlibs 3D-Tiefensortierung erzeugte Artefakte).
- `demo.py` – handgebautes Teil mit allen Klassen, Vergleich Vorhersage vs. Ground Truth → `demo_prediction.png`.
- `runs/` – trainierte Modelle (`full.pt`, `no_graph.pt`, `no_convexity.pt`) plus Logs und Testmetriken. `data/` ist nicht enthalten, mit `build_dataset.py` neu erzeugen (~2 min).

## Ergebnisse (4000 Teile, 400 im Test)

| Variante | Face-Acc. | mIoU | Teile 100 % |
|---|---|---|---|
| GNN, volle Attribute | 99.8 % | 99.2 % | 97.5 % |
| GNN ohne Konvexität | 99.4 % | 98.2 % | 94.0 % |
| MLP ohne Graph | 68.6 % | 44.7 % | 9.5 % |

Werte sind optimistisch, weil Train und Test aus demselben einfachen Generator stammen.

## Technische Hinweise

- Umgebung: `pip install cadquery-ocp torch numpy matplotlib`, getestet mit Python 3.13 und OCP 8.0.
- **OCP 8 API weicht von älteren Tutorials ab:** Casts sind `TopoDS.Face(s)` / `TopoDS.Edge(s)` ohne `_s`. Statische Methoden anderer Klassen behalten `_s` (z. B. `BRep_Tool.Surface_s`, `TopExp.MapShapes_s`). `TopTools_IndexedMapOfShape` fehlt, stattdessen `OCP.OCP.collections.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher` bzw. `IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher` für Kanten→Flächen.
- Behobener Fehler: Der Testpunkt fürs Labeling lag ursprünglich auf der Dreieckssehne. Bei konkav gekrümmten Flächen (verrundete Taschenecken) landete er ausserhalb des Werkzeugkörpers, die Fläche wurde als „stock“ gelabelt und das Modell lernte das mit. Lösung: Projektion auf die Fläche mit `GeomAPI_ProjectPointOnSurf`. Bei neuen Feature-Typen die Labels immer visuell prüfen (`demo.py`/`predict.py --png`).
- Bekannte Kleinigkeit: Zylinderflächen, die OCC in zwei Hälften teilt, sind teilweise nicht direkt miteinander verbunden, weil Kanten mit != 2 Nachbarflächen übersprungen werden.

## Nächste Schritte (offen)

1. Loader für MFCAD++ oder MFInstSeg (AAGNet-Datensatz) schreiben, um auf echten Benchmarks zu messen.
2. Instanzsegmentierung wie AAGNet: paarweise Affinität zwischen Flächen vorhersagen.
3. UV-Grid-Samples pro Fläche plus kleines CNN (UV-Net) als zusätzliche Knotenmerkmale.
4. Feature-Parameter (Durchmesser, Tiefe) aus gruppierten Flächen ableiten.
5. Mit echten Industrieteilen den Domain Gap testen.
6. Projekt als Git-Repo anlegen (dann auch Claude-Code-Cloud-Sitzungen mit `--teleport` möglich).

Referenzen aus der Einarbeitung: AAGNet (whjdark/AAGNet, nutzt DGL und occwl), MFCAD (hducg/MFCAD), Papers FeatureNet, UV-Net, BRepNet, Hierarchical CADNet, AAGNet.
