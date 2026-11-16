# AAG + GNN Feature Recognition – Prototyp

End-to-End-Prototyp für die Semesterarbeit: **STEP → B-Rep → Attributed Adjacency Graph → GNN → Feature-Klasse pro Fläche** (semantische Segmentierung, Phase 0 der Roadmap).

Läuft komplett auf CPU, ohne PyG/DGL. Datensatz erzeugen und trainieren dauert zusammen etwa 6 Minuten.

## Installation

```bash
./setup.sh               # legt .venv an und installiert requirements.txt
./setup.sh --cpu         # optional: PyTorch nur für CPU (kleinerer Download)
source .venv/bin/activate
```

Alternativ manuell: `pip install -r requirements.txt`.

`cadquery-ocp` sind die Python-Bindings für OpenCascade (wie pythonOCC, aber per pip installierbar). Getestet mit OCP 8.0 und Python 3.13. In OCP 8 heißen einige Aufrufe anders als in älteren Tutorials, z. B. `TopoDS.Face(...)` statt `topods.Face(...)` bzw. `TopoDS.Face_s(...)`.

## Ablauf

```bash
python build_dataset.py --n 4000 --out data      # ~2 min, synthetische Teile + Graphen
python train.py --out runs/full.pt               # ~4 min, Training + Test-Metriken
python predict.py data/step/part_00050.step --png out.png
```

Für Live-Demos gibt es eine kleine GUI (Eingabe, Vorhersage und ggf. Ground Truth nebeneinander, mit der Maus drehbar, Klick auf eine Fläche zeigt die Klassenwahrscheinlichkeiten):

```bash
python demo.py      # legt einmalig examples/demo_part.step (+ Labels) an
python gui.py       # optional: python gui.py teil.step
```

Ablationen:

```bash
python train.py --no_graph --out runs/no_graph.pt            # MLP pro Fläche, ohne Topologie
python train.py --drop_convexity --out runs/no_convexity.pt  # Graph ohne Kantenkonvexität
```

## Aufbau

| Datei | Inhalt | Roadmap |
|---|---|---|
| `aag/generate.py` | 85 % Platten (100–2000 mm, Standardstärken 6–50 mm, Ø ~19 mm) mit gefräster Aussenkontur, Kantenfasen/-rundungen und 1–8 Features; 15 % Quader wie bisher. Klassen: Durchgangsbohrung, Sackbohrung (auch in Schmalflächen), Tasche, Durchgangsnut (auch schräg), Falz/Absatz, Durchbruch (Cutout), Fase. Label pro Fläche über Abstandstest zum Werkzeugkörper. | Phase 7 |
| `aag/graph.py` | AAG: Knoten = Flächen, Kanten = gemeinsame B-Rep-Kanten. Konvexität aus Normalen und orientierter Kantentangente. | Phase 1–3 |
| `aag/model.py` | Edge-conditioned Message Passing (Konvexität in jeder Message), Residual + LayerNorm, globaler Readout. Batching wie in PyG. | Phase 4–5 |
| `train.py` | Split nach Bauteil 80/10/10, gewichtete Cross-Entropy, Face-Accuracy, mIoU, Anteil fehlerfreier Teile. | Phase 8 |
| `predict.py` | Inferenz auf beliebiger STEP-Datei, eingefärbte Darstellung. | Phase 9 |

### Attribute

Bewusst nur lageunabhängige Größen, damit das Modell rotations- und translationsinvariant ist:

- **Knoten:** Flächentyp (Ebene, Zylinder, Kegel, Kugel, Torus, sonstige), log. Flächeninhalt und Anteil an der Gesamtfläche, Anzahl innerer Loops, Zylinderradius (normiert).
- **Kanten:** konvex / konkav / glatt, Kurventyp (Linie, Kreis, sonstige), log. Kantenlänge, Winkel zwischen den Flächennormalen.

## Grenzen und nächste Schritte

- Synthetische Platten und Quader mit 7 Feature-Klassen. Für die Arbeit: auf MFCAD++ oder MFInstSeg wechseln (24 Klassen, viel mehr Überschneidungen), Lader schreiben, der deren Labels einliest.
- Synthetische Daten sind „sauber“. Mit echten Industrieteilen testen, um den Domain Gap zu sehen.
- Keine Instanzsegmentierung. Nächster Schritt nach AAGNet: paarweise Affinität zwischen Flächen vorhersagen.
- Keine UV-Grid-Geometrie. Ein kleines CNN auf UV-Samples pro Fläche (UV-Net) wäre die naheliegende Erweiterung.
- Feature-Parameter (Durchmesser, Tiefe) aus den gruppierten Flächen ableiten.

## Ergebnisse (Testsplit, 400 ungesehene Teile, 85 % Platten, 8 Klassen)

| Variante | Face-Accuracy | mIoU | Teile 100 % korrekt |
|---|---|---|---|
| GNN, volle Attribute | 98.6 % | 96.5 % | 84.0 % |
| GNN ohne Kantenkonvexität | 98.3 % | 95.0 % | 77.0 % |
| MLP pro Fläche, ohne Graph | 50.6 % | 25.9 % | 1.0 % |

IoU pro Klasse (volles GNN): stock 98.3, through_hole 93.4, blind_hole 95.8, pocket 97.7, through_slot 97.1, step 96.9, cutout 95.1, chamfer 98.0 %.

Zum Vergleich der alte Generator (nur Quader, 6 Klassen): 99.8 / 99.2 / 97.5 % (GNN), 99.4 / 98.2 / 94.0 % (ohne Konvexität), 68.6 / 44.7 / 9.5 % (MLP).

Die Topologie ist entscheidend: ohne Nachbarschaft kann eine ebene Fläche nicht wissen, ob sie Taschenboden, Nutwand oder Außenfläche ist. Konvexität hilft zusätzlich, das GNN kompensiert ihr Fehlen aber teilweise über den Winkel zwischen den Normalen.

`demo.py` baut eine Platte mit allen Klassen von Hand (nicht aus dem Generator) und vergleicht Vorhersage und Ground Truth: `demo_prediction.png`.

**Achtung:** Die Werte sind auf synthetischen Daten aus demselben Generator gemessen und daher optimistisch. Aussagekräftig wird es erst auf MFCAD++/MFInstSeg oder echten Teilen.
