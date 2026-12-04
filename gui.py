"""Kleine GUI für Live-Demos: STEP laden, Eingabe und Vorhersage nebeneinander.

    python gui.py [teil.step]

Maus ziehen = Teil drehen (alle Ansichten synchron).
Klick auf eine Fläche = Details: Flächentyp, Nachbarn, Klassenwahrscheinlichkeiten.
Ground Truth wird angezeigt, wenn zur STEP-Datei Labels existieren
(gleichnamige .npz daneben oder in data/graphs/).
"Farbe: Instanz" färbt jede Feature-Instanz (eine Bearbeitung) einzeln ein;
das braucht ein Modell mit Instanz-Kopf (z. B. runs/instance.pt). Ein Klick
hebt dann die ganze Instanz hervor. Problemfälle für die Auswahlliste
erzeugt ``find_cases.py`` (nach data/cases/).
"""

import glob
import os
import sys
import time
from typing import NamedTuple
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import numpy as np
import torch
from matplotlib.colors import to_rgb
from numpy.typing import NDArray
from PIL import Image, ImageChops, ImageTk

from aag.generate import CLASSES, mesh_shape
from aag.graph import AAG, build_aag
from aag.model import AAGNetLite, collate, group_instances
from predict import COLORS, View, _mesh, rasterize, read_step
from predict import load_model as _load_model_uncached

ROOT = os.path.dirname(os.path.abspath(__file__))
FACE_TYPES = ["Ebene", "Zylinder", "Kegel", "Kugel", "Torus", "sonstige"]
PALETTE = np.array([to_rgb(c) for c in COLORS])
INPUT_RGB = np.array(to_rgb("#b4b9c3"))
SELECT_RGB = np.array([1.0, 0.85, 0.1])
STOCK_RGB = np.array(to_rgb(COLORS[0]))
SIZE = 440  # Start-Kantenlänge einer Ansicht in Pixeln; wächst mit dem Fenster
MIN_SIZE = 220  # kleinste Ansicht
INFO_ROWS = 6  # Zeilen im Detailbereich
BAR_W = 180  # Länge eines Wahrscheinlichkeitsbalkens in Pixeln
PREVIEW_ABOVE = 520  # grössere Ansichten werden beim Drehen in halber Auflösung gerastert
DEFAULT_VIEW: View = (-55.0, 32.0)  # (Azimut, Elevation) in Grad


# ---------------------------------------------------------------- Rendering


def raster_ids(
    tris: NDArray[np.float64],
    tri_face: NDArray[np.int_],
    view: View,
    center: NDArray[np.float64],
    radius: float,
    size: int = SIZE,
) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Teil rastern und pro Pixel Flächenindex und Helligkeit liefern.

    Z-Buffer über ``predict.rasterize``, aber ohne Farben. So wird pro Ansicht nur
    einmal gerastert, eingefärbt wird danach beliebig (siehe :func:`compose`).

    Parameters
    ----------
    tris : ndarray, shape (n, 3, 3)
        Dreiecke in Weltkoordinaten.
    tri_face : ndarray of int, shape (n,)
        Flächenindex je Dreieck.
    view : View
        (Azimut, Elevation) in Grad.
    center : ndarray, shape (3,)
        Mittelpunkt des Teils.
    radius : float
        Umkugelradius des Teils. Fest pro Teil, damit sich die Skalierung beim
        Drehen nicht ändert.
    size : int, default SIZE
        Bildgrösse in Pixeln.

    Returns
    -------
    fid : ndarray of int32, shape (size, size)
        Flächenindex je Pixel, -1 = Hintergrund.
    shade : ndarray, shape (size, size)
        Helligkeit je Pixel in [0, 1].
    """
    s = 0.92 * size / (2 * radius)  # feste Skalierung -> kein "Pumpen" beim Drehen
    tri_id, shade = rasterize(tris, view, center, s, size)
    fid = np.where(tri_id >= 0, tri_face[np.maximum(tri_id, 0)], -1).astype(np.int32)
    return fid, shade


class Prepared(NamedTuple):
    """Vorberechnete Rasterdaten für :func:`compose`, siehe :func:`prepare`."""

    idx: NDArray[np.int32]  # fid + 1, 0 = Hintergrund
    light: NDArray[np.float32]  # Helligkeit, an Flächengrenzen halbiert, Hintergrund 1
    index_img: Image.Image | None  # idx als Palettenbild (nur bei < 256 Flächen)
    light_img: Image.Image  # light als RGB-Bild (für ImageChops.multiply)


def prepare(fid: NDArray[np.int32], shade: NDArray[np.float64]) -> Prepared:
    """Alles vorberechnen, was nur von der Rasterung abhängt, nicht von den Farben.

    Wird einmal pro Rasterung aufgerufen; :func:`compose` färbt danach jede
    Ansicht nur noch über eine Palette ein (schnell, in PIL statt numpy).

    Parameters
    ----------
    fid : ndarray of int32, shape (h, w)
        Flächenindex je Pixel aus :func:`raster_ids`, -1 = Hintergrund.
    shade : ndarray, shape (h, w)
        Helligkeit je Pixel aus :func:`raster_ids`.

    Returns
    -------
    Prepared
    """
    edge = np.zeros(fid.shape, dtype=bool)
    edge[1:, :] |= fid[1:, :] != fid[:-1, :]
    edge[:, 1:] |= fid[:, 1:] != fid[:, :-1]
    light = np.where(fid >= 0, shade, 1.0).astype(np.float32)
    light[edge] *= 0.5  # Flächengrenzen (auch zum Hintergrund) abdunkeln
    idx = (fid + 1).astype(np.int32)
    index_img = (
        Image.fromarray(idx.astype(np.uint8), mode="P") if idx.max() < 256 else None
    )
    light_img = Image.fromarray((light * 255).astype(np.uint8), mode="L").convert("RGB")
    return Prepared(idx, light, index_img, light_img)


def compose(
    prep: Prepared,
    face_rgb: NDArray[np.float64],
    selected: NDArray[np.bool_] | None = None,
) -> Image.Image:
    """Rasterbild einfärben, Flächengrenzen abdunkeln und die Auswahl markieren.

    Parameters
    ----------
    prep : Prepared
        Ergebnis von :func:`prepare`.
    face_rgb : ndarray, shape (n_faces, 3)
        RGB-Farbe je Fläche, Werte in [0, 1].
    selected : ndarray of bool, shape (n_faces,), optional
        Hervorzuhebende Flächen: 45 % eigene Farbe + 55 % Markierungsfarbe,
        danach schattiert wie alle Flächen.

    Returns
    -------
    PIL.Image.Image
        Fertiges RGB-Bild.
    """
    # Farbtabelle: Eintrag 0 = Hintergrund (weiss), danach eine Zeile je Fläche.
    lut = np.vstack([np.ones((1, 3)), face_rgb])
    if selected is not None and selected.any():
        sel = np.concatenate([[False], selected])
        lut[sel] = 0.45 * lut[sel] + 0.55 * SELECT_RGB
    lut8 = (lut.clip(0, 1) * 255).round().astype(np.uint8)
    if prep.index_img is not None:  # schneller Weg: Palette + Multiplikation in C
        img = prep.index_img.copy()
        palette = np.zeros((256, 3), dtype=np.uint8)
        palette[: len(lut8)] = lut8
        img.putpalette(palette.tobytes())
        return ImageChops.multiply(img.convert("RGB"), prep.light_img)
    img = lut8[prep.idx].astype(np.float32) * prep.light[..., None]
    return Image.fromarray(img.astype(np.uint8))


def instance_colors(inst: NDArray[np.int64]) -> NDArray[np.float64]:
    """Eine gut unterscheidbare Farbe je Instanz, stock (-1) grau.

    Parameters
    ----------
    inst : ndarray of int, shape (n_faces,)
        Instanz je Fläche, -1 = stock.

    Returns
    -------
    ndarray, shape (n_faces, 3)
        RGB je Fläche.
    """
    from colorsys import hsv_to_rgb

    rgb = np.tile(STOCK_RGB, (len(inst), 1))
    for k in range(int(inst.max()) + 1 if len(inst) else 0):
        hue = (k * 0.618034) % 1.0  # Goldener Schnitt: benachbarte Ids weit auseinander
        rgb[inst == k] = hsv_to_rgb(hue, 0.75 if k % 2 else 0.55, 0.95 if k % 2 else 0.8)
    return rgb


# ---------------------------------------------------------------- Daten / Modell

_models: dict[str, AAGNetLite] = (
    {}
)  # Pfad -> geladenes Modell, damit beim Umschalten nicht neu geladen wird


def load_model(path: str) -> AAGNetLite:
    """Modell aus einem Checkpoint laden, mit Cache.

    Parameters
    ----------
    path : str
        Checkpoint aus ``train.py``.

    Returns
    -------
    AAGNetLite
        Modell im Eval-Modus; bei erneutem Aufruf dieselbe Instanz.
    """
    if path not in _models:
        _models[path] = _load_model_uncached(path)
    return _models[path]


def find_truth(
    step_path: str, n_faces: int
) -> tuple[NDArray[np.int64] | None, NDArray[np.int64] | None]:
    """Ground-Truth-Labels (Klasse und Instanz) zu einer STEP-Datei suchen.

    Gesucht wird eine gleichnamige .npz neben der STEP-Datei (z. B. vom Demoteil)
    und in data/graphs/ (Teile aus build_dataset.py).

    Parameters
    ----------
    step_path : str
        Pfad der STEP-Datei.
    n_faces : int
        Flächenzahl des geladenen Teils; Labels mit anderer Länge werden verworfen.

    Returns
    -------
    y : ndarray of int64 or None
        Klassenindex je Fläche, oder ``None``, wenn nichts Passendes gefunden wurde.
    inst : ndarray of int64 or None
        Instanz je Fläche (-1 = stock), falls in der .npz vorhanden.
    """
    stem = os.path.splitext(os.path.basename(step_path))[0]
    for c in (
        os.path.splitext(step_path)[0] + ".npz",
        os.path.join(ROOT, "data", "graphs", stem + ".npz"),
    ):
        if os.path.exists(c):
            d = np.load(c)
            if len(d["y"]) == n_faces:
                return d["y"], (d["inst"] if "inst" in d else None)
    return None, None


def sample_files() -> list[str]:
    """Beispiel-STEP-Dateien für die Auswahlliste sammeln.

    Returns
    -------
    list of str
        Absolute Pfade aus examples/, data/cases/ (Problemfälle aus
        ``find_cases.py``) und data/step/, jeweils sortiert.
    """
    return [
        f
        for d in ("examples", os.path.join("data", "cases"), os.path.join("data", "step"))
        for f in sorted(glob.glob(os.path.join(ROOT, d, "*.step")))
    ]


# ---------------------------------------------------------------- GUI


class App:
    """Hauptfenster.

    Ablauf: :meth:`load` liest STEP, baut AAG und Mesh -> :meth:`run_model`
    rechnet die Vorhersage -> :meth:`redraw` zeichnet alle Ansichten. Beim
    Drehen wird nur neu gerastert (:func:`raster_ids`), beim Anklicken einer
    Fläche nur neu eingefärbt (:func:`compose`), das Modell läuft dabei nicht
    erneut.

    Parameters
    ----------
    root : tk.Tk
        Tk-Hauptfenster.
    initial : str, optional
        STEP-Datei, die beim Start geladen wird. Standard: das Demoteil bzw.
        die erste Beispieldatei.

    Attributes
    ----------
    g : AAG or None
        AAG des geladenen Teils.
    tris : ndarray, shape (n, 3, 3)
        Dreiecksnetz des Teils.
    tri_face : ndarray of int, shape (n,)
        Flächenindex je Dreieck.
    fid, shade : ndarray or None
        Ergebnis der letzten Rasterung (Flächen-ID- und Helligkeitsbild).
    pred : ndarray of int or None
        Vorhergesagte Klasse je Fläche.
    prob : ndarray or None
        Klassenwahrscheinlichkeiten je Fläche, shape (n_faces, n_classes).
    truth : ndarray of int or None
        Ground-Truth-Labels, falls vorhanden.
    sel : int or None
        Index der angeklickten Fläche.
    view : list of float
        Aktuelle Kamera (Azimut, Elevation) in Grad.
    """

    def __init__(self, root: tk.Tk, initial: str | None = None) -> None:
        self.root = root
        root.title("AAG + GNN Feature Recognition")
        self.view: list[float] = list(DEFAULT_VIEW)
        self.g: AAG | None = None
        self.truth: NDArray[np.int64] | None = None
        self.truth_inst: NDArray[np.int64] | None = None
        self.inst: NDArray[np.int64] | None = None  # vorhergesagte Instanz je Fläche
        self.inst_cls: NDArray[np.int64] | None = None
        self.sel: int | None = None
        self.drag: tuple[int, int, bool] | None = None  # (x, y, schon gezogen?)
        self.redraw_pending = False
        self.fid: NDArray[np.int32] | None = None
        self.shade: NDArray[np.float64] | None = None
        self.prep: Prepared | None = None  # vorberechnete Rasterdaten, siehe prepare()
        self.pred: NDArray[np.int_] | None = None
        self.prob: NDArray[np.float32] | None = None

        # Werkzeugleiste
        bar = ttk.Frame(root, padding=(8, 8, 8, 0))
        bar.pack(fill="x")
        ttk.Button(bar, text="STEP öffnen …", command=self.open_dialog).pack(
            side="left"
        )
        ttk.Label(bar, text="   Beispiel:").pack(side="left")
        self.files = sample_files()
        self.file_var = tk.StringVar()
        cb = ttk.Combobox(
            bar,
            textvariable=self.file_var,
            state="readonly",
            width=28,
            values=[os.path.relpath(f, ROOT) for f in self.files],
        )
        cb.pack(side="left")
        cb.bind(
            "<<ComboboxSelected>>",
            lambda e: self.load(os.path.join(ROOT, self.file_var.get())),
        )

        ttk.Label(bar, text="   Modell:").pack(side="left")
        self.models = {
            os.path.basename(p): p
            for p in sorted(glob.glob(os.path.join(ROOT, "runs", "*.pt")))
        }
        # Laufordner von train.py: runs/<Datum>_<Name>/model.pt
        self.models.update({
            os.path.basename(os.path.dirname(p)): p
            for p in sorted(glob.glob(os.path.join(ROOT, "runs", "*", "model.pt")))
        })
        default_model = next(
            (m for m in ("instance.pt", "full.pt") if m in self.models),
            next(iter(self.models), ""),
        )
        self.model_var = tk.StringVar(value=default_model)
        mb = ttk.Combobox(
            bar,
            textvariable=self.model_var,
            values=list(self.models),
            state="readonly",
            # breit genug für den längsten Namen, z. B. 20261201-205406_layers7_lr1e-3
            width=max([14, *(len(m) + 2 for m in self.models)]),
        )
        mb.pack(side="left")
        mb.bind("<<ComboboxSelected>>", lambda e: self.run_model())

        ttk.Label(bar, text="   Farbe:").pack(side="left")
        self.color_mode = tk.StringVar(value="class")
        for value, text in (("class", "Klasse"), ("instance", "Instanz")):
            ttk.Radiobutton(
                bar,
                text=text,
                value=value,
                variable=self.color_mode,
                command=self.on_color_mode,
            ).pack(side="left")

        self.gt_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            bar, text="Ground Truth", variable=self.gt_var, command=self.layout_panels
        ).pack(side="left", padx=(12, 0))
        ttk.Button(bar, text="Ansicht zurücksetzen", command=self.reset_view).pack(
            side="left", padx=(12, 0)
        )

        # Ansichten
        self.size = SIZE  # aktuelle Kantenlänge einer Ansicht, siehe apply_size()
        self.resize_job: str | None = None
        self.pframe = ttk.Frame(root, padding=8)  # wird am Ende von __init__ gepackt
        self.pframe.pack_propagate(False)  # Grösse kommt vom Fenster, nicht von den Bildern
        self.pframe.bind("<Configure>", self.on_resize)
        self.inner = ttk.Frame(self.pframe)  # hält die Ansichten zentriert
        self.inner.pack(expand=True)
        blank = ImageTk.PhotoImage(Image.new("RGB", (SIZE, SIZE), "white"))
        self.panels: dict[str, tuple[ttk.Frame, tk.Label, tk.StringVar]] = (
            {}
        )  # Schlüssel -> (Rahmen, Bild, Titel)
        for key, title in (
            ("input", "Eingabe (STEP, B-Rep-Flächen)"),
            ("pred", "Vorhersage GNN"),
            ("gt", "Ground Truth"),
        ):
            f = ttk.Frame(self.inner)
            title_var = tk.StringVar(value=title)
            ttk.Label(f, textvariable=title_var, font=("", 13, "bold")).pack(
                pady=(0, 4)
            )
            lbl = tk.Label(f, image=blank, borderwidth=1, relief="solid", bg="white")
            lbl.image = blank  # type: ignore[attr-defined]  # Referenz halten, sonst räumt Python das Bild weg
            lbl.pack()
            lbl.bind("<ButtonPress-1>", self.on_press)
            lbl.bind("<B1-Motion>", self.on_drag)
            lbl.bind("<ButtonRelease-1>", self.on_release)
            self.panels[key] = (f, lbl, title_var)

        # Legende + Details
        bottom = ttk.Frame(root, padding=(8, 0, 8, 8))
        self.bottom = bottom
        leg = ttk.LabelFrame(bottom, text="Klassen (Flächen)", padding=6)
        leg.pack(side="left", fill="y")
        self.count_vars: list[tk.StringVar] = []
        for i, (name, col) in enumerate(zip(CLASSES, COLORS)):
            tk.Label(leg, bg=col, width=2).grid(row=i, column=0, padx=(0, 6), pady=1)
            ttk.Label(leg, text=name).grid(row=i, column=1, sticky="w")
            v = tk.StringVar()
            ttk.Label(leg, textvariable=v, width=4, anchor="e").grid(row=i, column=2)
            self.count_vars.append(v)

        det = ttk.LabelFrame(bottom, text="Ausgewählte Fläche (anklicken)", padding=6)
        det.pack(side="left", fill="both", expand=True, padx=(8, 0))
        # Links eine Tabelle Bezeichnung | Wert, deren Werte bei Platzmangel
        # umbrechen; rechts fest die Wahrscheinlichkeitsbalken.
        self.info = ttk.Frame(det)
        self.info.pack(side="left", fill="both", expand=True, anchor="n")
        self.info.columnconfigure(1, weight=1)
        self.info.bind("<Configure>", self.on_info_resize)
        self.info_rows: list[tuple[ttk.Label, ttk.Label]] = []
        for r in range(INFO_ROWS):
            key = ttk.Label(self.info, font=("", 9, "bold"), foreground="#555")
            val = ttk.Label(self.info, justify="left", wraplength=260)
            key.grid(row=r, column=0, sticky="nw", padx=(0, 10), pady=1)
            val.grid(row=r, column=1, sticky="nw", pady=1)
            self.info_rows.append((key, val))
        # Balkengrafik nach der Schriftgrösse bemessen (hängt von der DPI-Skalierung ab).
        f = tkfont.nametofont("TkDefaultFont")
        self.bar_x = max(f.measure(c) for c in CLASSES) + 12  # Balkenanfang
        self.bar_row = f.metrics("linespace") + 6  # Zeilenhöhe
        self.bars = tk.Canvas(
            det,
            width=self.bar_x + BAR_W + 8 + f.measure("100.0 %"),
            height=len(CLASSES) * self.bar_row,
            highlightthickness=0,
            bg=root.cget("bg"),
        )
        # vor der Tabelle packen: die Balken behalten ihre Breite, die Tabelle nimmt den Rest
        self.bars.pack(side="right", anchor="n", padx=(12, 0), before=self.info)

        self.status = tk.StringVar(value="Bereit.")
        status = ttk.Label(
            root,
            textvariable=self.status,
            anchor="w",
            justify="left",
            padding=(8, 3),
            relief="sunken",
        )
        status.pack(side="bottom", fill="x")
        # Lange Statusmeldungen umbrechen statt abschneiden.
        status.bind(
            "<Configure>", lambda e: status.configure(wraplength=max(200, e.width - 16))
        )
        # Reihenfolge der pack-Aufrufe = Priorität: Statuszeile und Detailbereich
        # behalten ihre Höhe, die Ansichten bekommen den Rest des Fensters.
        bottom.pack(side="bottom", fill="x")
        self.pframe.pack(side="top", fill="both", expand=True)

        # Startgrösse: drei Ansichten à SIZE plus Werkzeugleiste und Detailbereich.
        root.update_idletasks()
        title_h = self.title_h = self.panels["input"][0].winfo_reqheight() - SIZE
        width = 3 * (SIZE + 14) + 16
        height = (
            bar.winfo_reqheight()
            + SIZE
            + title_h
            + 16
            + bottom.winfo_reqheight()
            + 30  # Statuszeile
        )
        root.geometry(f"{max(width, bar.winfo_reqwidth())}x{height}")
        root.minsize(
            max(2 * (MIN_SIZE + 14) + 16, bar.winfo_reqwidth()),
            height - SIZE + MIN_SIZE,
        )

        self.layout_panels()
        start = (
            initial
            or next((f for f in self.files if f.endswith("demo_part.step")), None)
            or (self.files[0] if self.files else None)
        )
        if start:
            root.after(50, lambda: self.load(start))

    # ---- Laden & Vorhersage

    def open_dialog(self) -> None:
        """Dateidialog öffnen und gewählte STEP-Datei laden."""
        p = filedialog.askopenfilename(
            initialdir=os.path.join(ROOT, "examples"),
            filetypes=[("STEP", "*.step *.stp *.STEP *.STP"), ("Alle", "*")],
        )
        if p:
            self.load(p)

    def load(self, path: str) -> None:
        """STEP laden, vernetzen, AAG bauen, Ground Truth suchen und Vorhersage starten.

        Parameters
        ----------
        path : str
            STEP-Datei. Bei Lesefehlern erscheint eine Fehlermeldung, das
            bisherige Teil bleibt geladen.
        """
        self.status.set(f"Lade {os.path.basename(path)} …")
        self.root.update_idletasks()
        try:
            t0 = time.time()
            shape = read_step(path)
            mesh_shape(shape)
            g = build_aag(shape)
            t_aag = time.time() - t0
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Fehler beim Laden", f"{path}\n\n{e}")
            self.status.set("Laden fehlgeschlagen.")
            return
        meshes = [_mesh(f) for f in g["faces"]]
        self.g, self.path, self.t_aag = g, path, t_aag
        self.tris = np.concatenate(meshes)
        self.tri_face = np.repeat(np.arange(len(meshes)), [len(m) for m in meshes])
        pts = self.tris.reshape(-1, 3)
        self.center = (pts.min(0) + pts.max(0)) / 2
        self.radius = np.linalg.norm(pts - self.center, axis=1).max()
        self.truth, self.truth_inst = find_truth(path, len(g["faces"]))
        self.sel = None
        self.fid = None  # altes Bild/alte Vorhersage gehören zum vorherigen Teil -> erst nach run_model zeichnen
        self.pred = self.prob = self.inst = self.inst_cls = None
        try:
            rel = os.path.relpath(path, ROOT)
        except ValueError:  # Windows: Datei auf anderem Laufwerk als das Projekt
            rel = ".."
        self.file_var.set(rel if not rel.startswith("..") else "")
        self.layout_panels()
        self.run_model()

    def run_model(self) -> None:
        """Gewähltes Modell auf das aktuelle Teil anwenden, Legende/Statuszeile aktualisieren, neu zeichnen."""
        if self.g is None or not self.model_var.get():
            return
        name = self.model_var.get()
        t0 = time.time()
        b = collate([self.g])
        model = load_model(self.models[name])
        with torch.no_grad():
            logits, feat = model(
                b["x"], b["edge_index"], b["edge_attr"], b["batch"], return_features=True
            )
            self.prob = logits.softmax(-1).numpy()
            self.pred = self.prob.argmax(-1)
            self.inst = self.inst_cls = None
            if model.instance_head and "pair_index" in b:
                pair_prob = torch.sigmoid(
                    model.pair_logits(feat, b["pair_index"], b["pair_attr"])
                ).numpy()
                self.inst, self.inst_cls = group_instances(
                    self.pred, b["pair_index"].numpy(), pair_prob,
                    edge_index=self.g["edge_index"],
                )
        t_inf = time.time() - t0
        for i, v in enumerate(self.count_vars):
            v.set(str(int((self.pred == i).sum())))
        n, e = len(self.pred), self.g["edge_index"].shape[1] // 2
        msg = (
            f"{os.path.basename(self.path)}  ·  {n} Flächen, {e} AAG-Kanten  ·  "
            f"STEP→AAG {self.t_aag * 1000:.0f} ms, Inferenz {t_inf * 1000:.0f} ms ({name})"
        )
        title = (
            "Vorhersage GNN" if name != "no_graph.pt" else "Vorhersage MLP (ohne Graph)"
        )
        if self.truth is not None:
            ok = int((self.pred == self.truth).sum())
            title += f"  –  {ok}/{n} korrekt"
            wrong = np.where(self.pred != self.truth)[0]
            if len(wrong):
                msg += (
                    "  ·  falsch: Fläche "
                    + ", ".join(map(str, wrong[:12]))
                    + (" …" if len(wrong) > 12 else "")
                )
        else:
            msg += "  ·  keine Ground Truth vorhanden"
        if self.inst is not None:
            msg += f"  ·  {len(self.inst_cls)} Instanzen"
            if self.truth_inst is not None:
                ok_inst, n_true = self.instance_matches()
                msg += f" (GT {n_true}, davon {ok_inst} exakt getroffen)"
        elif self.color_mode.get() == "instance":
            msg += "  ·  Modell ohne Instanz-Kopf"
        self.pred_title = title
        self.update_titles()
        self.status.set(msg)
        self.update_info()
        self.redraw(full=True)

    def instance_matches(self) -> tuple[int, int]:
        """Wie viele GT-Instanzen exakt (Flächenmenge und Klasse) vorhergesagt sind.

        Returns
        -------
        n_ok : int
            Exakt getroffene Instanzen.
        n_true : int
            Anzahl GT-Instanzen.
        """
        assert self.inst is not None and self.truth_inst is not None and self.truth is not None
        pred_sets = {
            frozenset(np.where(self.inst == k)[0].tolist()): int(c)
            for k, c in enumerate(self.inst_cls)
        }
        n_true = int(self.truth_inst.max()) + 1
        n_ok = 0
        for k in range(n_true):
            faces = frozenset(np.where(self.truth_inst == k)[0].tolist())
            if faces and pred_sets.get(faces) == int(self.truth[min(faces)]):
                n_ok += 1
        return n_ok, n_true

    def instance_mode(self) -> bool:
        """True, wenn nach Instanzen eingefärbt wird und Instanzen vorhergesagt wurden."""
        return self.color_mode.get() == "instance" and self.inst is not None

    def update_titles(self) -> None:
        """Titel der Vorhersage- und GT-Ansicht je nach Farbmodus setzen."""
        if self.instance_mode():
            assert self.inst_cls is not None
            title = f"Instanzen Vorhersage ({len(self.inst_cls)})"
            if self.truth_inst is not None:
                ok_inst, n_true = self.instance_matches()
                title += f"  –  {ok_inst}/{n_true} exakt"
            self.panels["pred"][2].set(title)
            self.panels["gt"][2].set("Instanzen Ground Truth")
        else:
            self.panels["pred"][2].set(getattr(self, "pred_title", "Vorhersage GNN"))
            self.panels["gt"][2].set("Ground Truth")

    def on_color_mode(self) -> None:
        """Farbmodus umgeschaltet: Titel, Details und Bilder aktualisieren."""
        self.update_titles()
        self.update_info()
        self.redraw()


    # ---- Darstellung

    def layout_panels(self) -> None:
        """Ansichten anordnen; die Ground-Truth-Ansicht nur, wenn aktiviert und Labels vorhanden."""
        for f, _, _ in self.panels.values():
            f.pack_forget()
        keys = ["input", "pred"]
        if self.gt_var.get() and self.truth is not None:
            keys.append("gt")
        for k in keys:
            self.panels[k][0].pack(side="left", padx=6)
        self.n_panels = len(keys)
        self.apply_size()
        if self.fid is not None:
            self.redraw()

    def on_resize(self, _ev: tk.Event) -> None:
        """Fenstergrösse geändert: Ansichten kurz danach neu skalieren.

        Tk schickt beim Ziehen am Fensterrand viele Ereignisse; neu gerastert
        wird erst, wenn 120 ms lang keins mehr kam.
        """
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(120, self.apply_size)

    def apply_size(self) -> None:
        """Kantenlänge der Ansichten aus dem verfügbaren Platz berechnen und neu zeichnen."""
        self.resize_job = None
        w, h = self.pframe.winfo_width(), self.pframe.winfo_height()
        if w <= 1 or h <= 1:  # noch nicht angezeigt
            return
        n = getattr(self, "n_panels", 2)
        title_h = getattr(self, "title_h", 34)  # Titelzeile über jedem Bild
        size = int(min((w - 16) / n - 14, h - 16 - title_h - 4))
        size = max(MIN_SIZE, size)
        if size == self.size:
            return
        self.size = size
        if self.g is None or self.pred is None:
            blank = ImageTk.PhotoImage(Image.new("RGB", (size, size), "white"))
            for _, lbl, _ in self.panels.values():
                lbl.configure(image=blank)
                lbl.image = blank  # type: ignore[attr-defined]
            return
        self.redraw(full=True)

    def redraw(self, full: bool = False, preview: bool = False) -> None:
        """Ansichten neu zeichnen.

        Parameters
        ----------
        full : bool, default False
            True rastert neu (nötig nach Drehen oder Grössenänderung), sonst
            wird nur neu eingefärbt.
        preview : bool, default False
            Beim Drehen: grosse Ansichten in halber Auflösung rastern und
            hochskalieren, damit das Drehen flüssig bleibt.
        """
        if self.g is None or self.pred is None:
            return
        res = self.size // 2 if preview and self.size > PREVIEW_ABOVE else self.size
        stale = self.fid is None or self.shade is None or self.fid.shape[0] != res
        if full or stale:
            self.fid, self.shade = raster_ids(
                self.tris, self.tri_face, self.view, self.center, self.radius, size=res
            )
            self.prep = prepare(self.fid, self.shade)
        n = len(self.g["faces"])
        sel_face = np.zeros(n, dtype=bool)
        if self.sel is not None:
            sel_face[self.sel] = True
        colors = {"input": np.tile(INPUT_RGB, (n, 1)), "pred": PALETTE[self.pred]}
        highlight = {"input": sel_face, "pred": sel_face, "gt": sel_face}
        if self.truth is not None:
            colors["gt"] = PALETTE[self.truth]
        if self.instance_mode():
            assert self.inst is not None
            colors["pred"] = instance_colors(self.inst)
            if self.sel is not None and self.inst[self.sel] >= 0:
                highlight["pred"] = self.inst == self.inst[self.sel]
            if self.truth_inst is not None:
                colors["gt"] = instance_colors(self.truth_inst)
                if self.sel is not None and self.truth_inst[self.sel] >= 0:
                    highlight["gt"] = self.truth_inst == self.truth_inst[self.sel]
        for k, rgb in colors.items():
            img = compose(self.prep, rgb, highlight[k])
            if img.size[0] != self.size:
                img = img.resize((self.size, self.size), Image.BILINEAR)
            ph = ImageTk.PhotoImage(img)
            lbl = self.panels[k][1]
            lbl.configure(image=ph)
            lbl.image = ph  # type: ignore[attr-defined]  # Referenz halten

    def schedule_redraw(self) -> None:
        """Neuzeichnen beim nächsten Leerlauf von Tk; fasst viele Mausereignisse zu einem Bild zusammen."""
        if not self.redraw_pending:
            self.redraw_pending = True

            def go() -> None:
                self.redraw_pending = False
                self.redraw(full=True, preview=self.drag is not None)

            self.root.after_idle(go)

    def reset_view(self) -> None:
        """Kamera auf die Standardansicht zurücksetzen."""
        self.view = list(DEFAULT_VIEW)
        self.redraw(full=True)

    # ---- Maus

    def on_press(self, ev: tk.Event) -> None:
        """Maustaste gedrückt: Startpunkt des Ziehens merken.

        Parameters
        ----------
        ev : tk.Event
            Mausereignis mit Pixelposition ``ev.x``, ``ev.y`` in der Ansicht.
        """
        self.drag = (ev.x, ev.y, False)

    def on_drag(self, ev: tk.Event) -> None:
        """Ziehen dreht die Kamera: horizontal = Azimut, vertikal = Elevation (begrenzt auf ±85°).

        Parameters
        ----------
        ev : tk.Event
            Mausereignis mit Pixelposition ``ev.x``, ``ev.y`` in der Ansicht.
        """
        if self.drag is None or self.g is None:
            return
        x0, y0, _ = self.drag
        dx, dy = ev.x - x0, ev.y - y0
        if abs(dx) + abs(dy) < 2:
            return
        self.view[0] -= 0.5 * dx
        self.view[1] = float(np.clip(self.view[1] + 0.5 * dy, -85, 85))
        self.drag = (ev.x, ev.y, True)
        self.schedule_redraw()

    def on_release(self, ev: tk.Event) -> None:
        """Loslassen ohne Ziehen = Klick: Fläche unter dem Mauszeiger (ab)wählen.

        Parameters
        ----------
        ev : tk.Event
            Mausereignis mit Pixelposition ``ev.x``, ``ev.y`` in der Ansicht.
        """
        moved = self.drag is not None and self.drag[2]
        self.drag = None
        if moved:  # nach dem Drehen in voller Auflösung nachzeichnen
            self.redraw(full=True)
            return
        if self.fid is None:
            return
        if 0 <= ev.y < self.size and 0 <= ev.x < self.size:
            scale = self.fid.shape[0] / self.size  # falls noch ein Vorschaubild aktiv ist
            f = int(self.fid[int(ev.y * scale), int(ev.x * scale)])
            self.sel = None if f < 0 or f == self.sel else f
            self.update_info()
            self.redraw()

    def on_info_resize(self, ev: tk.Event) -> None:
        """Umbruchbreite der Werte an die Breite des Detailbereichs anpassen."""
        key_w = max((k.winfo_reqwidth() for k, _ in self.info_rows), default=0)
        wrap = max(120, ev.width - key_w - 16)
        for _, val in self.info_rows:
            val.configure(wraplength=wrap)

    def set_info(self, rows: list[tuple[str, str]]) -> None:
        """Detailtabelle füllen; nicht benötigte Zeilen werden ausgeblendet.

        Parameters
        ----------
        rows : list of (str, str)
            (Bezeichnung, Wert) je Zeile, höchstens :data:`INFO_ROWS`.
        """
        for r, (key, val) in enumerate(self.info_rows):
            if r < len(rows):
                key.configure(text=rows[r][0])
                val.configure(text=rows[r][1])
                key.grid()
                val.grid()
            else:
                key.grid_remove()
                val.grid_remove()

    def update_info(self) -> None:
        """Detailbereich für die ausgewählte Fläche füllen: Typ, Nachbarn, Vorhersage, Instanz, Balkendiagramm."""
        self.bars.delete("all")
        if self.sel is None or self.g is None or self.pred is None or self.prob is None:
            self.set_info([("", "Klick auf eine Fläche in einer der Ansichten.")])
            return
        i = self.sel
        x = self.g["x"][i]
        ftype = FACE_TYPES[
            int(np.argmax(x[:6]))
        ]  # die ersten 6 Attribute sind der Flächentyp-One-Hot
        nb = len(set(self.g["edge_index"][1][self.g["edge_index"][0] == i].tolist()))
        rows = [
            ("Fläche", f"{i}  ·  {ftype}  ·  {nb} Nachbarn im AAG"),
            ("Vorhersage", f"{CLASSES[self.pred[i]]} ({self.prob[i].max() * 100:.1f} %)"),
        ]
        if self.truth is not None:
            ok = "✓" if self.truth[i] == self.pred[i] else "✗"
            rows.append(("Ground Truth", f"{CLASSES[self.truth[i]]}  {ok}"))
        if self.inst is not None and self.inst_cls is not None:
            k = int(self.inst[i])
            faces: set[int] = set()
            if k < 0:
                rows.append(("Instanz", "keine (stock)"))
            else:
                faces = set(np.where(self.inst == k)[0].tolist())
                rows.append(("Instanz", f"{len(faces)} Flächen  ·  {CLASSES[self.inst_cls[k]]}"))
            if self.truth_inst is not None and self.truth is not None:
                t = int(self.truth_inst[i])
                if t < 0:
                    rows.append(("Instanz GT", "keine (stock)"))
                else:
                    t_faces = set(np.where(self.truth_inst == t)[0].tolist())
                    if k >= 0 and faces == t_faces:
                        same_cls = self.inst_cls[k] == self.truth[i]
                        verdict = "✓ exakt" if same_cls else "✓ Flächen, ✗ Klasse"
                    elif k >= 0 and faces > t_faces:
                        verdict = "✗ mit anderer Instanz verschmolzen"
                    elif k >= 0 and faces < t_faces:
                        verdict = "✗ zerteilt"
                    else:
                        verdict = "✗ abweichend"
                    rows.append(("Instanz GT", f"{len(t_faces)} Flächen  ·  {verdict}"))
        self.set_info(rows)
        x0, h = self.bar_x, self.bar_row
        for k, (name, col, p) in enumerate(zip(CLASSES, COLORS, self.prob[i])):
            y = k * h + 3
            self.bars.create_text(0, y + (h - 6) / 2, text=name, anchor="w")
            self.bars.create_rectangle(x0, y, x0 + BAR_W, y + h - 6, outline="#999")
            if BAR_W * p >= 1:  # sonst bliebe bei 0 % ein farbiger Strich
                self.bars.create_rectangle(
                    x0, y, x0 + BAR_W * p, y + h - 6, fill=col, outline=""
                )
            self.bars.create_text(
                x0 + BAR_W + 6, y + (h - 6) / 2, text=f"{p * 100:5.1f} %", anchor="w"
            )

def enable_dpi_awareness() -> None:
    """Unter Windows mit Skalierung (z. B. 125 %) scharf statt hochskaliert zeichnen."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):  # ältere Windows-Versionen
            pass


if __name__ == "__main__":
    enable_dpi_awareness()
    root = tk.Tk()
    App(root, sys.argv[1] if len(sys.argv) > 1 else None)
    root.mainloop()
