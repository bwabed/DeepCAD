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
python train.py --name base                      # ~5 min, Training + Test-Auswertung
python predict.py data/step/part_00050.step --png out.png
```

Jeder Trainingslauf bekommt einen eigenen Ordner `runs/<Datum>-<Zeit>_<name>/` mit `config.json` (alle Hyperparameter, Parameterzahl, Git-Commit, Dauer, beste Epoche), `train.log`, `history.csv` und `learning_curves.png` (Loss Train/Val, Validierungsmetriken, Lernrate pro Epoche), `model.pt` (bestes Modell auf Validierung) und `test/` mit der Auswertung auf dem Testsplit:

| Datei | Inhalt |
|---|---|
| `metrics.csv` | alle Metriken mit 95-%-Bootstrap-Intervall über die Teile |
| `per_class.csv` | Precision, Recall, IoU, F1, Instanz-F1, PQ pro Klasse |
| `confusion.csv` / `.png` | Konfusionsmatrix der Flächen |
| `strata.csv` | Hauptmetriken nach Platte/Quader, Anzahl Features, sich berührende Features |
| `parts.csv` | eine Zeile pro Teil (falsche Flächen, Instanzfehler) |

Metriken (Definitionen in `aag/metrics.py`): Face-Accuracy, mIoU, Macro-F1, Anteil fehlerfreier Teile, Kalibrierung (ECE); mit Instanz-Kopf Instanz-P/R/F1 (exakt), Panoptic Quality (PQ = SQ × RQ, Matching ab IoU 0.5), verschmolzene/zerteilte Instanzen, Teile ohne Instanzfehler, Paar-F1; dazu Inferenzzeit pro Teil.

Warum diese Metriken:

- **mIoU statt Face-Accuracy als Hauptmetrik.** Die meisten Flächen sind `stock`; ein Modell, das seltene Klassen vernachlässigt, hat trotzdem eine hohe Face-Accuracy. Face-Accuracy wird nur zur Vergleichbarkeit mit der Literatur (AAGNet, MFCAD++) angegeben.
- **Anteil fehlerfreier Teile** ist die praxisnächste Zahl: Ein Teil mit einer einzigen falschen Fläche muss trotzdem manuell geprüft werden.
- **Instanz-F1 (exakt) und PQ zusammen.** Die exakte Metrik entspricht der Feature- bzw. Werkzeugliste, die nachgelagert gebraucht wird. PQ zählt eine Instanz auch dann als gefunden, wenn ihr einzelne Flächen fehlen. Der Abstand zwischen beiden zeigt, ob Fehler knapp daneben oder grob sind.
- **Unsicherheit immer mit angeben.** Bei 400 Testteilen streuen Läufe mit verschiedenen Seeds um etwa ±0.3 Prozentpunkte im Instanz-F1. Unterschiede unter etwa einem Prozentpunkt sind mit einem einzelnen Lauf nicht vom Zufall zu unterscheiden. Varianten deshalb mit mindestens 3 Seeds vergleichen. Das Bootstrap-Intervall in `metrics.csv` erfasst nur die Unsicherheit durch den endlichen Testsatz, nicht die durch das Training.
- **Vorschlag für die Haupttabelle der Arbeit:** mIoU, Instanz-F1, PQ und Anteil fehlerfreier Teile, jeweils als Mittelwert ± Standardabweichung über Seeds. Dazu die Konfusionsmatrix als Grafik und die Aufschlüsselung nach Komplexität aus `strata.csv`.

Hyperparameter testen und vergleichen (Läufe, die sich nur im Seed unterscheiden, werden zu Mittelwert ± Standardabweichung zusammengefasst):

```bash
python train.py --name dim128 --dim 128 --seed 0
python train.py --name dim128 --dim 128 --seed 1
python evaluate.py --summary runs/2026*        # -> runs/summary.csv, runs/summary_grouped.csv
python evaluate.py runs/<lauf>                 # Lauf neu auswerten (z. B. --threshold 0.8)
python evaluate.py --model runs/instance.pt --out runs/instance_eval   # alte Checkpoints
```

Einstellbar in `train.py`: `--epochs --bs --lr --weight_decay --grad_clip --class_weight_power --dim --layers --emb_dim --lambda_inst --hard_weight --threshold --seed` sowie die Ablationen.

Für Live-Demos gibt es eine kleine GUI (Eingabe, Vorhersage und ggf. Ground Truth nebeneinander, mit der Maus drehbar, Klick auf eine Fläche zeigt die Klassenwahrscheinlichkeiten):

```bash
python demo.py      # legt einmalig examples/demo_part.step (+ Labels) an
python gui.py       # optional: python gui.py teil.step
```

Enthalten die Daten Instanz-Labels (Standard bei `build_dataset.py`), lernt `train.py` zusätzlich den Instanz-Kopf (`--no_instance` schaltet ihn ab). Teile mit Instanzfehlern für die GUI exportieren (nach `data/cases/`, erscheinen in der Auswahlliste):

```bash
python find_cases.py --model runs/instance.pt --n 20
```

Ablationen:

```bash
python train.py --name no_graph --no_graph                # MLP pro Fläche, ohne Topologie
python train.py --name no_convexity --drop_convexity      # Graph ohne Kantenkonvexität
```

## Aufbau

| Datei | Inhalt | Roadmap |
|---|---|---|
| `aag/generate.py` | 85 % Platten (100–2000 mm, Standardstärken 6–50 mm, Ø ~19 mm) mit gefräster Aussenkontur, Kantenfasen/-rundungen und 1–8 Features; 15 % Quader wie bisher. Klassen: Durchgangsbohrung, Sackbohrung (auch in Schmalflächen), Tasche, Durchgangsnut (auch schräg), Falz/Absatz, Durchbruch (Cutout), Fase. Label pro Fläche über Abstandstest zum Werkzeugkörper. | Phase 7 |
| `aag/graph.py` | AAG: Knoten = Flächen, Kanten = gemeinsame B-Rep-Kanten. Konvexität aus Normalen und orientierter Kantentangente. | Phase 1–3 |
| `aag/model.py` | Edge-conditioned Message Passing (Konvexität in jeder Message), Residual + LayerNorm, globaler Readout. Batching wie in PyG. Grafische Übersicht: [docs/architektur.html](docs/architektur.html). | Phase 4–5 |
| `train.py` | Split nach Bauteil 80/10/10, gewichtete Cross-Entropy, Face-Accuracy, mIoU, Anteil fehlerfreier Teile. | Phase 8 |
| `predict.py` | Inferenz auf beliebiger STEP-Datei, eingefärbte Darstellung. | Phase 9 |

### Attribute

Bewusst nur lageunabhängige Größen, damit das Modell rotations- und translationsinvariant ist:

- **Knoten:** Flächentyp (Ebene, Zylinder, Kegel, Kugel, Torus, sonstige), log. Flächeninhalt und Anteil an der Gesamtfläche, Anzahl innerer Loops, Zylinderradius (normiert).
- **Kanten:** konvex / konkav / glatt, Kurventyp (Linie, Kreis, sonstige), log. Kantenlänge, Winkel zwischen den Flächennormalen.

## Grenzen und nächste Schritte

- Synthetische Platten und Quader mit 7 Feature-Klassen. Für die Arbeit: auf MFCAD++ oder MFInstSeg wechseln (24 Klassen, viel mehr Überschneidungen), Lader schreiben, der deren Labels einliest.
- Synthetische Daten sind „sauber“. Mit echten Industrieteilen testen, um den Domain Gap zu sehen.
- Train und Test stammen aus demselben Generator, alle Zahlen sind daher optimistisch. Günstiger erster Schritt vor MFCAD++ und echten Teilen: ein zweiter Testsatz mit veränderten Generator-Parametern (andere Dicken, mehr Features pro Teil, neue Formen), ausgewertet mit `evaluate.py --model ... --data <neuer Ordner>` (wertet derzeit nur den Testanteil von 10 % aus; für einen reinen Testsatz bräuchte `evaluate.py` noch eine Option, alle Teile zu nehmen). Das zeigt, wie stark das Modell an die Trainingsverteilung gebunden ist.
- Instanzsegmentierung ist umgesetzt (siehe Entwicklungsverlauf). Etwa die Hälfte der verbleibenden Instanzfehler ist semantisch (Tasche ↔ Cutout ↔ Sackloch), der nächste Hebel ist eher die Klassifikation.
- Keine UV-Grid-Geometrie. Ein kleines CNN auf UV-Samples pro Fläche (UV-Net) wäre die naheliegende Erweiterung.
- Feature-Parameter (Durchmesser, Tiefe) aus den gruppierten Flächen ableiten.

## Entwicklungsverlauf (Schritt für Schritt)

Ausgangspunkt war der Prototyp für semantische Segmentierung auf MFCAD-artigen Quadern (6 Klassen, 99.8 % Face-Accuracy). Danach:

1. **Generator auf die Zieldomäne umgestellt.** 85 % der Teile sind jetzt Platten: Länge und Breite 100–2000 mm, Dicke aus Standardstärken 6–50 mm (Mittel ~19 mm). Die Aussenkontur bekommt Ausklinkungen und verrundete oder abgeschrägte Ecken (gelabelt als stock). Neue Klassen **cutout** (Durchbrüche in Taschenformen: Rechteck, Kreis, Langloch, Ellipse, Polygon, L, U, frei) und **chamfer** (schräge Fläche an einer Konturkante, 10–60°, volle oder Teilhöhe; auch Rundungen horizontaler Kanten). Nuten teils mit geneigten Flanken oder schräg in der Draufsicht, Sacklöcher teils in den Schmalflächen. Die Labels wurden visuell und mit einem Normalen-Test über 255 Platten geprüft, die Demo ist eine Platte mit allen Klassen. Ergebnis: 98.6 % Face-Accuracy, mIoU 96.5 %.
2. **GUI an 8 Klassen angepasst.**
3. **Instanzsegmentierung eingeführt.** Eine Instanz ist eine Bearbeitung (ein Werkzeugkörper), auch wenn ihre Flächen nicht zusammenhängen. Das trifft auf ~8.5 % der Instanzen zu, z. B. eine Nut, die ein Cutout durchtrennt. Das Modell sagt für jedes Flächenpaar „gleiche Instanz“ vorher. Weil die Knotenattribute lageunabhängig sind, sähen zwei gleiche Bohrungen sonst identisch aus. Deshalb bekommt der Paar-Kopf lageunabhängige Paarmerkmale: Schwerpunktabstand und Hop-Distanz im Graphen. Gradient Clipping beseitigt einen Einbruch im Training. Ergebnis: Instanz-F1 91.0 %, Recall getrennter Instanzen 65.1 %.
4. **Koplanarität als Paarmerkmal.** Getrennte Stücke einer Nut, Fase oder eines Falzes liegen in derselben Ebene. Neue Merkmale: Parallelität der Flächen und Versatz zur Ebene bzw. Achse der anderen Fläche. Ergebnis: F1 92.5 %, getrennte 73.3 %.
5. **Werkzeuge zur Fehleranalyse.** `find_cases.py` exportiert Teile mit Instanzfehlern. Die GUI färbt im Modus „Instanz“ jede Instanz einzeln ein und zeigt beim Klick, ob eine Instanz exakt erkannt, verschmolzen oder zerteilt ist.
6. **GUI überarbeitet.** Die Ansichten wachsen mit dem Fenster. Der Detailbereich bricht lange Zeilen um, statt sie abzuschneiden. Unter Windows mit Skalierung zeichnet die GUI scharf (DPI-Unterstützung).
7. **Rendering beschleunigt.** Der Rasterizer arbeitet vektorisiert über Scanline-Spans statt mit einer Schleife über die Dreiecke: pixelgleich, 3–15× schneller. Eingefärbt wird mit PIL. Drehen in der GUI bei 1300 px: 362 → 200 ms.
8. **Verschmolzene Instanzen analysiert und behoben.** Trainingsbeispiele mit mehreren gleichklassigen Instanzen gibt es genug (2328 von 3200 Teilen). Aber 64 von 66 verschmolzenen Paaren hatten keine gemeinsame Ebene, wären also geometrisch trennbar. Drei Massnahmen:
   - **Average Linkage statt Union-Find** beim Gruppieren: Ein einzelnes falsches Flächenpaar verschmilzt keine Instanzen mehr. Ergebnis: F1 94.5 %, ohne neues Training.
   - **Bodenversatz als Paarmerkmal:** Wände einer Tasche teilen den Boden, Wände zweier Taschen unterschiedlicher Tiefe nicht. Ergebnis: F1 95.3 %.
   - **Schwierige Paare stärker gewichten** (gleiche Klasse, andere Instanz). Verschmolzene gleichklassige Paare: 66 → 10. Ergebnis: F1 95.2 %, getrennte 84.3 %, Teile mit Instanzfehlern 92 → 59 von 400.

9. **Vorsichtiger gruppieren, Instanzen nur zusammenhängend.** In der Praxis ist eine verschmolzene Instanz schlimmer als eine zerteilte.
   - **Threshold 0.5 → 0.7:** `pos_weight` im Training verschiebt die Paarwahrscheinlichkeiten nach oben; 0.5 entsprach nur etwa 26 % echter Wahrscheinlichkeit. Verschmolzene Instanzen 14 → 11, zerteilte 22 → 35. Über 0.8 sinken die Verschmelzungen kaum noch, die Zerteilungen explodieren.
   - **Neue Definition:** Eine Instanz ist eine *zusammenhängende* Bearbeitung. Eine Fase, die eine Ausklinkung unterbricht, sind jetzt zwei Instanzen. Grund: Die übrigen Verschmelzungen betrafen fast nur Instanzen, die sich nicht berühren. Lokal sieht eine durch ein Cutout geteilte Tasche aus wie zwei gleich tiefe Taschen, die alte Definition war also mehrdeutig. `build_dataset.py` teilt die Instanz-Labels nach AAG-Komponenten auf (20 097 → 22 177 Instanzen).
   - **Aufteilung beim Gruppieren:** `group_instances` zerlegt jede Gruppe in ihre zusammenhängenden Teile. Das ist unter der neuen Definition nie falsch.
   - Ergebnis: verschmolzene Instanzen 14 → 3 von ~2200, Instanz-F1 95.4 %. Neu trainiert auf den neuen Labels (3 Seeds: F1 95.4 / 94.9 / 95.2 %, verschmolzen 3 / 1 / 5). Das alte Modell mit derselben Gruppierung ist gleich gut oder knapp besser (F1 95.7 %, `runs/instance_toolbody.pt`); der Gewinn kommt also aus Threshold und Aufteilung, nicht aus dem Neutraining.

Stand (`runs/instance.pt`): Face-Accuracy 98.7 %, mIoU 96.7 %, Instanz-F1 95.4 % (P 94.7 / R 96.2), 3 verschmolzene und 26 zerteilte Instanzen auf 400 Testteilen. Etwa die Hälfte der verbleibenden Instanzfehler ist semantisch, also richtig gruppiert, aber falsch klassifiziert.

10. **Evaluierung ausgebaut, Hyperparameter-Suche.** `train.py` legt pro Lauf einen Ordner mit Konfiguration, Lernkurven und Testauswertung an; `evaluate.py` berechnet zusätzlich Macro-F1, Kalibrierung (ECE), Panoptic Quality, Teile ohne Instanzfehler, Bootstrap-Konfidenzintervalle und Teilgruppen (Platte/Quader, Anzahl Features, sich berührende Features) und fasst Läufe über Seeds zusammen. Sechs Varianten mit je 3 Seeds (Mittelwert ± Standardabweichung, Testsplit):

    | Variante | mIoU | Teile 100 % | Instanz-F1 | PQ | Teile ohne Instanzfehler | verschm. / zerteilt | Parameter | ms/Teil |
    |---|---|---|---|---|---|---|---|---|
    | 5 Layer, lr 2e-3 (bisher) | 96.70 ± 0.23 | 84.8 ± 0.6 | 95.00 ± 0.16 | 95.54 ± 0.16 | 81.9 ± 0.4 | 4.3 / 27.0 | 413k | 5.2 |
    | 5 Layer, lr 1e-3 | 96.60 ± 0.32 | 84.6 ± 1.7 | 95.57 ± 0.26 | 95.84 ± 0.19 | 82.8 ± 1.1 | 5.0 / 17.3 | 413k | 5.1 |
    | 5 Layer, dim 128 | 96.81 ± 0.30 | 86.1 ± 0.8 | 95.45 ± 0.26 | 95.97 ± 0.25 | 83.3 ± 0.4 | 4.0 / 24.3 | 725k | 5.3 |
    | **7 Layer** (neuer Standard) | **96.98 ± 0.12** | **86.9 ± 0.8** | **96.10 ± 0.24** | **96.32 ± 0.14** | **84.2 ± 0.8** | 4.3 / **16.7** | 553k | 5.9 |
    | 7 Layer, lr 1e-3 | 96.90 ± 0.11 | 86.3 ± 0.3 | 95.70 ± 0.40 | 96.11 ± 0.35 | 83.2 ± 0.8 | 4.0 / 20.3 | 553k | 6.1 |
    | 9 Layer | 96.86 ± 0.18 | 86.9 ± 0.4 | 95.87 ± 0.34 | 96.24 ± 0.33 | 83.9 ± 1.0 | 3.7 / 19.3 | 693k | 7.1 |

    Ergebnis: 7 Layer sind klar besser als 5 (alle drei Seeds vor allen drei Seeds der Basis), vor allem weniger zerteilte Instanzen; das grössere Blickfeld im Graphen hilft bei sich berührenden Features. 9 Layer und die Kombination mit lr 1e-3 bringen nichts mehr dazu; die Unterschiede zwischen den drei besten Varianten liegen im Rauschen. Einzelne Läufe streuen um etwa ±0.3 Prozentpunkte im Instanz-F1, Vergleiche brauchen deshalb mehrere Seeds. Fehler häufen sich bei Teilen mit 6+ Features (nur ~74 % fehlerfrei) und bei sich berührenden Features (Instanz-F1 ~93.5 % gegenüber ~98.8 % bei getrennten). Kurze Einbrüche der Validierungs-Accuracy treten trotz Clipping in etwa der Hälfte der Läufe auf, schaden dem besten Checkpoint (Epoche 21–29) aber nicht.

    Ab etwa Epoche 24 sinkt der Validierungs-Loss nicht mehr (um 0.11), während der Trainings-Loss bis etwa 0.04 weiterfällt: eine leichte Überanpassung am Schluss. Mehr als 30 Epochen bringen deshalb vermutlich nichts.

    Fehlerbild der drei besten Läufe (`runs/2026*`, je `test/per_class.csv` und `test/confusion.csv`):

    - **`cutout` ist die mit Abstand schwächste Klasse bei den Instanzen:** Instanz-F1 86.8–90.7 %, alle anderen Klassen 96–99 %. Semantisch (IoU ~96 %) liegt cutout dagegen im Mittelfeld. Cutouts werden also meist richtig klassifiziert, aber falsch gruppiert. Das ist der naheliegende Startpunkt für die Fehleranalyse mit `find_cases.py`.
    - **Häufigste Verwechslungen** (Flächen, Summe über 400 Testteile): pocket → blind_hole 26–28, pocket → cutout 21–26, cutout → stock 10–27, stock → cutout 11–21, chamfer → stock 17–19, cutout → through_hole 10. Die meisten betreffen Taschen, Durchbrüche und die Kontur, also Features, deren Flächen lokal gleich aussehen und sich vor allem durch Tiefe oder Durchgang unterscheiden.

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
