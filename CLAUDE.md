# CLAUDE.md – AAG + GNN Feature Recognition (Semesterarbeit)

Antworte auf Deutsch. Gemeinsame Semesterarbeit von Dimitri und einem Kollegen zu Machining Feature Recognition auf CAD-Modellen mit Attributed Adjacency Graphs (AAG) und Graph Neural Networks.

## Stand

Funktionierender End-to-End-Prototyp für **semantische Segmentierung** (eine Feature-Klasse pro B-Rep-Fläche):
STEP → B-Rep (OpenCascade) → AAG → GNN → Klasse pro Fläche. Ursprünglich in einer Cloud-Sitzung gebaut, dann hierher kopiert. Nicht unter Git-Versionierung (noch kein Repo).

Klassen (`aag/generate.py: CLASSES`): stock, through_hole, blind_hole, pocket, through_slot, step, cutout, chamfer (neue Klassen hinten angehängt, alte Indizes unverändert).

## Dateien

- `aag/generate.py` – synthetischer Datensatz, Zieldomäne Plattenbearbeitung.
  - 85 % **Platten** (`_make_panel`): L, B gleichverteilt 100–2000 mm (schmale Streifen möglich), Dicke aus Standardstärken (`PANEL_THICKNESSES`, Schwerpunkt 16/18/19, Mittel ~19 mm). Reihenfolge: Ecken in Draufsicht verrunden/abschrägen → Ausklinkungen (Rechteck mit Fräserradius oder Kreis) → Kantenfasen/-rundungen → 1–8 Features.
  - Konturbearbeitung (alles, was man von oben in der Aussenkontur sieht) ist **stock** und kommt nicht in die Tool-Liste. Kann sich später ändern.
  - **chamfer**: schräge Fläche an einer horizontalen Konturkante, 10–60° gegen die Senkrechte, von oben oder unten, 50 % volle Höhe, 60 % volle Kantenlänge (`_chamfer_wedge`). Rundungen horizontaler Kanten (Fillet, `_round_edges`) zählen auch als chamfer; deren Werkzeugkörper wird als `vorher - nachher` rekonstruiert.
  - Features: through_hole, blind_hole (25 % in Schmalflächen, mittig in der Dicke), pocket und cutout (gleiche Formen: Rechteck, Kreis, Langloch, Ellipse, reguläres Polygon, L, U, freies Polygon; gedreht, polygonale mit Fräserradius), through_slot (20 % geneigte Flanken ±15–45°, Flanken parallel; 25 % schräg in der Draufsicht), step = Falz entlang einer Kante.
  - 15 % **Quader** wie ursprünglich (`_make_block`, nur alte Klassen, alle 6 Seiten).
  - Cuts, die ungültig sind oder das Teil in mehrere Solids zerlegen, werden übersprungen (`try_cut`).
  - Label pro Fläche: Testpunkt (Schwerpunkt des grössten Netzdreiecks, **auf die Fläche zurückprojiziert**) liegt auf welchem Werkzeugkörper (Abstand < 1e-3)? Werkzeuge in umgekehrter Reihenfolge geprüft, spätere Features gewinnen.
- `aag/graph.py` – B-Rep → AAG. Knoten = Flächen, Kanten = gemeinsame B-Rep-Kanten (beidseitig gespeichert, Nahtkanten übersprungen).
  - Knotenattribute (NODE_DIM=10, bewusst lageinvariant): Flächentyp one-hot (Ebene, Zylinder, Kegel, Kugel, Torus, sonst), log(Fläche/Gesamtfläche), Flächenanteil, Anzahl innerer Loops, Zylinderradius/√Gesamtfläche.
  - Kantenattribute (EDGE_DIM=9): konvex/konkav/glatt, Kurventyp (Linie, Kreis, sonst), log. Länge, cos/sin des Normalenwinkels.
  - Konvexität: Tangente der Kante so orientiert wie in Fläche 1, `(n1 × n2) · t > 0` → konvex; Winkel < 2° → glatt. Verifiziert: Quader alle konvex, Taschenrand konvex, Taschenboden/-wände konkav.
- `aag/model.py` – `AAGNetLite` in reinem PyTorch (kein PyG/DGL). Edge-conditioned Message Passing, 7 Layer (Standard seit Hyperparameter-Suche; alte Checkpoints ohne `layers`-Eintrag haben 5), dim 96, Mean+Max-Aggregation, Residual + LayerNorm, globaler Mean-Readout an jeden Knoten angehängt. `collate()` batcht Graphen wie PyG.
  - Optionaler **Instanz-Kopf** (`instance_head=True`): Embedding `z` pro Fläche, Paar-MLP auf `[|z_i-z_j|, z_i*z_j, Paarmerkmale]` → Logit „gleiche Instanz“. Paarmerkmale (`pair_attributes`, lageinvariant, PAIR_DIM=9): Schwerpunktabstand, dessen log, Hop-Distanz im AAG (max. 8), benachbart, Parallelität |d_i·d_j|, Versatz zur Ebene/Achse der anderen Fläche (+ Flag), **Bodenversatz** (`floor_offset`: Bodenkandidaten = über konkave Kante angrenzende Ebenen + Fläche selbst; kleinster Abstand paralleler Kandidaten; Wände einer Tasche teilen den Boden → 0) (+ Flag). Nötig, weil gleiche Features an verschiedenen Orten sonst identische Embeddings haben. `collate()` liefert alle Paare i<j pro Graph. `group_instances()`: agglomeratives Clustering mit Average Linkage über Nicht-Stock-Flächen (zusammenlegen, solange mittlere Paarwahrscheinlichkeit > 0.5), Klasse per Mehrheitsentscheid. Vorher Union-Find über alle Paare > 0.5: ein einzelnes falsches Paar verschmolz ganze Instanzen (F1 92.5 → 94.5 % allein durch den Wechsel).
  - Instanz = eine **zusammenhängende** Bearbeitung: Werkzeugkörper-Labels werden in `build_dataset.py` mit `aag.graph.split_instances` nach AAG-Komponenten aufgeteilt (Fase durch Ausklinkung unterbrochen = zwei Instanzen). Früher zählten getrennte Stücke als eine Instanz (~8.5 %); das war lokal mehrdeutig (geteilte Tasche ↔ zwei gleich tiefe Taschen) und führte zu sicheren Verschmelzungen.
  - `group_instances(..., threshold=INSTANCE_THRESHOLD=0.7, edge_index=...)`: Threshold 0.7 statt 0.5, weil `pos_weight` (~3) die Wahrscheinlichkeiten nach oben schiebt; mit `edge_index` wird jede Gruppe in zusammenhängende Teile zerlegt. Alle Aufrufer (train, predict, gui, find_cases) übergeben `edge_index`. Ziel: lieber zerteilen als verschmelzen.
- `build_dataset.py` – erzeugt N Teile parallel nach `data/graphs/*.npz` (x, edge_index, edge_attr, pos = Flächenschwerpunkt/√Gesamtfläche, y, inst = Instanz-ID oder -1), jedes 50. Teil zusätzlich als STEP nach `data/step/`.
- `train.py` – Split nach Bauteil 80/10/10 (Seed 0), gewichtete CE (√ inverse Häufigkeit), AdamW + OneCycle. Metriken: Face-Accuracy, mIoU, Anteil fehlerfreier Teile. Flags `--no_graph`, `--drop_convexity` für Ablationen. Mit Instanz-Labels zusätzlich BCE auf Paaren von Feature-Flächen (`--lambda_inst`, pos_weight = neg/pos; schwierige Negative = gleiche Klasse, andere Instanz, mit `--hard_weight` 5 gewichtet), abschaltbar mit `--no_instance`; Metriken Instanz-P/R/F1 (exakte Flächenmenge + Klasse), Anzahl verschmolzener und zerteilter Instanzen, Paar-F1. `--seed` für Gewichte/Batch-Reihenfolge (Split bleibt fest). Gradient Clipping 1.0 (behebt den Loss-Einbruch).
- `train.py` legt pro Lauf `runs/<Datum>-<Zeit>_<name>/` an: `config.json`, `train.log`, `history.csv`, `learning_curves.png`, `model.pt` (speichert auch dim/layers/emb_dim/threshold), `test/` (Auswertung). Weitere Flags: `--weight_decay --grad_clip --class_weight_power --dim --layers --emb_dim --threshold`.
- `aag/metrics.py` – Metriken aus additiven Zählungen pro Teil (dadurch Bootstrap-Intervalle und Teilgruppen billig): Face-Acc, mIoU, Macro-F1, Teile 100 %, ECE, Instanz-P/R/F1 (exakt), PQ/SQ/RQ (IoU > 0.5, Mittel über Feature-Klassen), merged/split, Teile ohne Instanzfehler, Paar-F1.
- `evaluate.py` – Split, `load`, gemeinsame Loss-Funktion (`compute_loss`), Vorhersage und Bericht als CSV (`metrics.csv` mit Bootstrap-CI, `per_class.csv`, `confusion.csv/.png`, `strata.csv`, `parts.csv`). `--summary runs/2026*` → `summary.csv` + `summary_grouped.csv` (Seeds gepoolt, Mittel ± Std). Reproduziert die alten Werte von `runs/instance.pt` exakt.
- `predict.py` – STEP laden, Vorhersage (`predict_instances()` mit Instanzen), Rendering mit eigenem kleinem Z-Buffer-Rasterizer (matplotlibs 3D-Tiefensortierung erzeugte Artefakte).
- `gui.py` – Tk-GUI: Eingabe, Vorhersage, Ground Truth nebeneinander, drehbar, Klick zeigt Details. Farbmodus „Instanz“ (braucht Modell mit Instanz-Kopf) färbt Instanzen einzeln und hebt beim Klick die ganze Instanz hervor. Auswahlliste: `examples/`, `data/cases/`, `data/step/`.
- `find_cases.py` – wertet ein Instanz-Modell auf dem Testsplit aus, zählt Fehlertypen (merged/split/class/other) und exportiert die schlechtesten Teile als STEP nach `data/cases/` (Labels findet die GUI über `data/graphs/`).
- `demo.py` – handgebaute Platte (600×400×19) mit allen Klassen plus Konturbearbeitung, Vergleich Vorhersage vs. Ground Truth → `demo_prediction.png`.
- `runs/` – trainierte Modelle (`full.pt`, `no_graph.pt`, `no_convexity.pt`: nur Semantik; `instance.pt`: mit Instanz-Kopf, trainiert auf zusammenhängenden Instanzen; `instance_toolbody.pt`: gleiches Modell auf alten Werkzeugkörper-Labels, zum Vergleich) plus Logs und Testmetriken. `data/` ist nicht enthalten, mit `build_dataset.py` neu erzeugen (~2 min).

## Ergebnisse (Platten-Generator, 8 Klassen; 4000 Teile, 400 im Test)

| Variante | Face-Acc. | mIoU | Teile 100 % |
|---|---|---|---|
| GNN, volle Attribute | 98.6 % | 96.5 % | 84.0 % |
| GNN ohne Konvexität | 98.3 % | 95.0 % | 77.0 % |
| MLP ohne Graph | 50.6 % | 25.9 % | 1.0 % |

Schwächste Klasse: through_hole (IoU 93.4 %), vermutlich Verwechslung mit runden Cutouts und Kreisausklinkungen der Kontur (stock). Training mit lr 2e-3 hatte in Epoche 8 einen kurzen Einbruch (Accuracy 36 %), hat sich erholt; ggf. lr senken oder Gradient Clipping. Demoplatte: 52/52 Flächen korrekt.
Alter Generator (nur Quader, 6 Klassen) zum Vergleich: 99.8 / 99.2 / 97.5 %.

Instanzsegmentierung (Testsplit, 400 Teile):

| Variante | Instanz-F1 | P / R | Recall getrennte | Teile mit Instanzfehlern | mIoU |
|---|---|---|---|---|---|
| Distanz + Hop, Union-Find | 91.0 % | 92.4 / 89.7 | 65.1 % | – | 96.7 % |
| + Koplanarität, Union-Find | 92.5 % | 93.8 / 91.1 | 73.3 % | 92 | 96.9 % |
| gleiches Modell, Average Linkage | 94.5 % | 94.7 / 94.2 | 81.4 % | – | 96.9 % |
| + Bodenversatz | 95.3 % | 95.3 / 95.2 | 83.7 % | 58 | 97.1 % |
| + schwierige Paare ×5 | 95.2 % | 94.8 / 95.6 | 84.3 % | 59 | 96.9 % |

Danach Definition geändert (Instanz = zusammenhängend, s. o.), Threshold 0.7 + Aufteilung in Komponenten. Neue Labels, daher nicht direkt mit oben vergleichbar:

| Variante (neue Labels, 400 Testteile) | Instanz-F1 | P / R | verschmolzen | zerteilt | mIoU |
|---|---|---|---|---|---|
| altes Modell, Threshold 0.5, ohne Aufteilung | 95.2 %* | | 14 | 22 | 96.9 % |
| altes Modell + Threshold 0.7 + Aufteilung (`instance_toolbody.pt`) | 95.7 % | 95.1 / 96.4 | 3 | 20 | 96.9 % |
| neu trainiert + Threshold 0.7 + Aufteilung (`runs/instance.pt`) | 95.4 % | 94.7 / 96.2 | 3 | 26 | 96.7 % |

\* auf alten Labels. Neutraining Seeds 0/1/2: F1 95.4 / 94.9 / 95.2 %, verschmolzen 3 / 1 / 5 → der Gewinn kommt aus Threshold + Aufteilung, nicht aus den neuen Labels. Über Threshold 0.8 sinken Verschmelzungen kaum, Zerteilungen steigen stark.

Verschmolzene gleichklassige Paare (mit wahren Klassen gruppiert): 66 → 20 (Bodenversatz) → 10 (schwierige Paare), dafür mehr zerteilte Instanzen. Rest v. a. sich nicht berührende Fasen/Cutouts. Etwa die Hälfte der verbleibenden Instanzfehler ist jetzt semantisch (Tasche ↔ Cutout ↔ Sackloch, Teilflächen als stock) → nächster Hebel eher Klassifikation. Trainingsdaten haben genug gleichklassige Instanzpaare (2328/3200 Teile, 875 mit sich berührenden). Rein semantisch mit Clipping: 98.9 % / mIoU 97.2 %.

Hyperparameter-Suche mit neuer Evaluierung (je 3 Seeds, Testsplit, Mittel ± Std; Läufe in `runs/2026*`, Übersicht `runs/summary_grouped.csv`):

| Variante | mIoU | Teile 100 % | Instanz-F1 | PQ | zerteilt |
|---|---|---|---|---|---|
| 5 Layer, lr 2e-3 | 96.70 ± 0.23 | 84.8 ± 0.6 | 95.00 ± 0.16 | 95.54 ± 0.16 | 27.0 |
| 5 Layer, lr 1e-3 | 96.60 ± 0.32 | 84.6 ± 1.7 | 95.57 ± 0.26 | 95.84 ± 0.19 | 17.3 |
| 5 Layer, dim 128 | 96.81 ± 0.30 | 86.1 ± 0.8 | 95.45 ± 0.26 | 95.97 ± 0.25 | 24.3 |
| **7 Layer** (Standard) | 96.98 ± 0.12 | 86.9 ± 0.8 | 96.10 ± 0.24 | 96.32 ± 0.14 | 16.7 |
| 7 Layer, lr 1e-3 | 96.90 ± 0.11 | 86.3 ± 0.3 | 95.70 ± 0.40 | 96.11 ± 0.35 | 20.3 |
| 9 Layer | 96.86 ± 0.18 | 86.9 ± 0.4 | 95.87 ± 0.34 | 96.24 ± 0.33 | 19.3 |

7 Layer klar besser als 5, darüber kein Gewinn; Top 3 im Rauschen. Seed-Streuung ~±0.3 Pp. im Instanz-F1 → immer mehrere Seeds vergleichen. Schwachstellen: Teile mit 6+ Features (~74 % fehlerfrei), sich berührende Features (Instanz-F1 ~93.5 %). Architekturgrösse scheint ausgereizt, nächster Hebel eher Merkmale oder Fehleranalyse.

Werte sind optimistisch, weil Train und Test aus demselben einfachen Generator stammen.

## Technische Hinweise

- Umgebung: `pip install cadquery-ocp torch numpy matplotlib`, getestet mit Python 3.13 und OCP 8.0.
- **OCP 8 API weicht von älteren Tutorials ab:** Casts sind `TopoDS.Face(s)` / `TopoDS.Edge(s)` ohne `_s`. Statische Methoden anderer Klassen behalten `_s` (z. B. `BRep_Tool.Surface_s`, `TopExp.MapShapes_s`). `TopTools_IndexedMapOfShape` fehlt, stattdessen `OCP.OCP.collections.IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher` bzw. `IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher` für Kanten→Flächen.
- Behobener Fehler: Der Testpunkt fürs Labeling lag ursprünglich auf der Dreieckssehne. Bei konkav gekrümmten Flächen (verrundete Taschenecken) landete er ausserhalb des Werkzeugkörpers, die Fläche wurde als „stock“ gelabelt und das Modell lernte das mit. Lösung: Projektion auf die Fläche mit `GeomAPI_ProjectPointOnSurf`. Bei neuen Feature-Typen die Labels immer visuell prüfen (`demo.py`/`predict.py --png`).
- Bekannte Kleinigkeit: Zylinderflächen, die OCC in zwei Hälften teilt, sind teilweise nicht direkt miteinander verbunden, weil Kanten mit != 2 Nachbarflächen übersprungen werden.

## Nächste Schritte (offen)

1. Loader für MFCAD++ oder MFInstSeg (AAGNet-Datensatz) schreiben, um auf echten Benchmarks zu messen.
2. Instanzsegmentierung verbessern (Grundversion umgesetzt, s. o.), Instanzen in der GUI anzeigen.
3. UV-Grid-Samples pro Fläche plus kleines CNN (UV-Net) als zusätzliche Knotenmerkmale.
4. Feature-Parameter (Durchmesser, Tiefe) aus gruppierten Flächen ableiten.
5. Mit echten Industrieteilen den Domain Gap testen.
6. Projekt als Git-Repo anlegen (dann auch Claude-Code-Cloud-Sitzungen mit `--teleport` möglich).

Referenzen aus der Einarbeitung: AAGNet (whjdark/AAGNet, nutzt DGL und occwl), MFCAD (hducg/MFCAD), Papers FeatureNet, UV-Net, BRepNet, Hierarchical CADNet, AAGNet.
