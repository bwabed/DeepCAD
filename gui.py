"""Kleine GUI für Live-Demos: STEP laden, Eingabe und Vorhersage nebeneinander.

    python gui.py [teil.step]

Maus ziehen = Teil drehen (alle Ansichten synchron).
Klick auf eine Fläche = Details: Flächentyp, Nachbarn, Klassenwahrscheinlichkeiten.
Ground Truth wird angezeigt, wenn zur STEP-Datei Labels existieren
(gleichnamige .npz daneben oder in data/graphs/).
"""
import glob
import os
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch
from matplotlib.colors import to_rgb
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from PIL import Image, ImageTk

from aag.generate import CLASSES
from aag.graph import EDGE_DIM, NODE_DIM, build_aag
from aag.model import AAGNetLite, collate
from predict import COLORS, _mesh, read_step

ROOT = os.path.dirname(os.path.abspath(__file__))
FACE_TYPES = ["Ebene", "Zylinder", "Kegel", "Kugel", "Torus", "sonstige"]
PALETTE = np.array([to_rgb(c) for c in COLORS])
INPUT_RGB = np.array(to_rgb("#b4b9c3"))
SELECT_RGB = np.array([1.0, 0.85, 0.1])
SIZE = 440
DEFAULT_VIEW = (-55.0, 32.0)


# ---------------------------------------------------------------- Rendering

def raster_ids(tris, tri_face, view, center, radius, size=SIZE):
    """Z-Buffer wie predict._raster, liefert aber pro Pixel den Flächenindex (-1 = Hintergrund)
    und die Helligkeit. So wird pro Ansicht nur einmal gerastert, eingefärbt wird danach beliebig."""
    az, el = np.radians(view)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross([0, 0, 1], d)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    light = d + 0.6 * up + 0.3 * right
    light /= np.linalg.norm(light)
    s = 0.92 * size / (2 * radius)            # feste Skalierung -> kein "Pumpen" beim Drehen
    fid = np.full((size, size), -1, dtype=np.int32)
    shade = np.zeros((size, size))
    zb = np.full((size, size), -np.inf)
    for t, f in zip(tris, tri_face):
        n = np.cross(t[1] - t[0], t[2] - t[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        sh = 0.35 + 0.65 * abs(n @ light) / nn
        q = np.stack([(t - center) @ right, (t - center) @ up], 1) * s + size / 2
        z = (t - center) @ d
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
        zz = (w0 * z[0] + w1 * z[1] + w2 * z[2])[m]
        yy, xx = (Y[m] - .5).astype(int), (X[m] - .5).astype(int)
        front = zz > zb[yy, xx]
        yy, xx = yy[front], xx[front]
        zb[yy, xx] = zz[front]
        fid[yy, xx] = f
        shade[yy, xx] = sh
    return fid[::-1], shade[::-1]


def compose(fid, shade, face_rgb, selected=None):
    """Färbt das Flächen-ID-Bild ein, zeichnet Flächengrenzen und markiert die Auswahl."""
    img = np.ones(fid.shape + (3,))
    m = fid >= 0
    img[m] = face_rgb[fid[m]] * shade[m, None]
    if selected is not None:
        s = fid == selected
        img[s] = 0.45 * img[s] + 0.55 * SELECT_RGB
    edge = np.zeros_like(m)
    edge[1:, :] |= fid[1:, :] != fid[:-1, :]
    edge[:, 1:] |= fid[:, 1:] != fid[:, :-1]
    img[edge] *= 0.5
    return Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8))


# ---------------------------------------------------------------- Daten / Modell

_models = {}


def load_model(path):
    if path not in _models:
        ck = torch.load(path, map_location="cpu")
        m = AAGNetLite(NODE_DIM, EDGE_DIM, len(CLASSES), use_graph=ck["use_graph"])
        m.load_state_dict(ck["state"])
        m.eval()
        _models[path] = m
    return _models[path]


def find_truth(step_path, n_faces):
    stem = os.path.splitext(os.path.basename(step_path))[0]
    for c in (os.path.splitext(step_path)[0] + ".npz", os.path.join(ROOT, "data", "graphs", stem + ".npz")):
        if os.path.exists(c):
            y = np.load(c)["y"]
            if len(y) == n_faces:
                return y
    return None


def sample_files():
    return (sorted(glob.glob(os.path.join(ROOT, "examples", "*.step")))
            + sorted(glob.glob(os.path.join(ROOT, "data", "step", "*.step"))))


# ---------------------------------------------------------------- GUI

class App:
    def __init__(self, root, initial=None):
        self.root = root
        root.title("AAG + GNN Feature Recognition")
        self.view = list(DEFAULT_VIEW)
        self.g = None
        self.sel = None
        self.drag = None
        self.redraw_pending = False
        self.fid = None
        self.pred = self.prob = None

        # Werkzeugleiste
        bar = ttk.Frame(root, padding=(8, 8, 8, 0))
        bar.pack(fill="x")
        ttk.Button(bar, text="STEP öffnen …", command=self.open_dialog).pack(side="left")
        ttk.Label(bar, text="   Beispiel:").pack(side="left")
        self.files = sample_files()
        self.file_var = tk.StringVar()
        cb = ttk.Combobox(bar, textvariable=self.file_var, state="readonly", width=30,
                          values=[os.path.relpath(f, ROOT) for f in self.files])
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self.load(os.path.join(ROOT, self.file_var.get())))

        ttk.Label(bar, text="   Modell:").pack(side="left")
        self.models = {os.path.basename(p): p for p in sorted(glob.glob(os.path.join(ROOT, "runs", "*.pt")))}
        self.model_var = tk.StringVar(value="full.pt" if "full.pt" in self.models else next(iter(self.models), ""))
        mb = ttk.Combobox(bar, textvariable=self.model_var, values=list(self.models), state="readonly", width=16)
        mb.pack(side="left")
        mb.bind("<<ComboboxSelected>>", lambda e: self.run_model())

        self.gt_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Ground Truth", variable=self.gt_var,
                        command=self.layout_panels).pack(side="left", padx=(12, 0))
        ttk.Button(bar, text="Ansicht zurücksetzen", command=self.reset_view).pack(side="left", padx=(12, 0))

        # Ansichten
        self.pframe = ttk.Frame(root, padding=8)
        self.pframe.pack()
        blank = ImageTk.PhotoImage(Image.new("RGB", (SIZE, SIZE), "white"))
        self.panels = {}
        for key, title in (("input", "Eingabe (STEP, B-Rep-Flächen)"), ("pred", "Vorhersage GNN"),
                           ("gt", "Ground Truth")):
            f = ttk.Frame(self.pframe)
            title_var = tk.StringVar(value=title)
            ttk.Label(f, textvariable=title_var, font=("", 14, "bold")).pack(pady=(0, 4))
            lbl = tk.Label(f, image=blank, borderwidth=1, relief="solid", bg="white")
            lbl.image = blank
            lbl.pack()
            lbl.bind("<ButtonPress-1>", self.on_press)
            lbl.bind("<B1-Motion>", self.on_drag)
            lbl.bind("<ButtonRelease-1>", self.on_release)
            self.panels[key] = (f, lbl, title_var)

        # Legende + Details
        bottom = ttk.Frame(root, padding=(8, 0, 8, 8))
        bottom.pack(fill="x")
        leg = ttk.LabelFrame(bottom, text="Klassen (Anzahl Flächen in der Vorhersage)", padding=6)
        leg.pack(side="left", fill="y")
        self.count_vars = []
        for i, (name, col) in enumerate(zip(CLASSES, COLORS)):
            tk.Label(leg, bg=col, width=2).grid(row=i, column=0, padx=(0, 6), pady=1)
            ttk.Label(leg, text=name).grid(row=i, column=1, sticky="w")
            v = tk.StringVar()
            ttk.Label(leg, textvariable=v, width=4, anchor="e").grid(row=i, column=2)
            self.count_vars.append(v)

        det = ttk.LabelFrame(bottom, text="Ausgewählte Fläche (anklicken)", padding=6)
        det.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.info_var = tk.StringVar(value="Klick auf eine Fläche in einer der Ansichten.")
        ttk.Label(det, textvariable=self.info_var, justify="left", width=38).pack(side="left", anchor="n")
        self.bars = tk.Canvas(det, width=330, height=6 * 20, highlightthickness=0, bg=root.cget("bg"))
        self.bars.pack(side="left", anchor="n", padx=(8, 0))

        self.status = tk.StringVar(value="Bereit.")
        ttk.Label(root, textvariable=self.status, anchor="w", padding=(8, 3), relief="sunken").pack(fill="x")

        self.layout_panels()
        start = initial or next((f for f in self.files if f.endswith("demo_part.step")), None) \
            or (self.files[0] if self.files else None)
        if start:
            root.after(50, lambda: self.load(start))

    # ---- Laden & Vorhersage

    def open_dialog(self):
        p = filedialog.askopenfilename(initialdir=os.path.join(ROOT, "examples"),
                                       filetypes=[("STEP", "*.step *.stp *.STEP *.STP"), ("Alle", "*")])
        if p:
            self.load(p)

    def load(self, path):
        self.status.set(f"Lade {os.path.basename(path)} …")
        self.root.update_idletasks()
        try:
            t0 = time.time()
            shape = read_step(path)
            BRepMesh_IncrementalMesh(shape, 0.2, False, 0.3, True)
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
        self.truth = find_truth(path, len(g["faces"]))
        self.sel = None
        self.fid = None          # altes Bild/alte Vorhersage gehören zum vorherigen Teil -> erst nach run_model zeichnen
        self.pred = self.prob = None
        rel = os.path.relpath(path, ROOT)
        self.file_var.set(rel if not rel.startswith("..") else "")
        self.layout_panels()
        self.run_model()

    def run_model(self):
        if self.g is None or not self.model_var.get():
            return
        name = self.model_var.get()
        t0 = time.time()
        b = collate([self.g])
        with torch.no_grad():
            self.prob = load_model(self.models[name])(b["x"], b["edge_index"], b["edge_attr"],
                                                      b["batch"]).softmax(-1).numpy()
        t_inf = time.time() - t0
        self.pred = self.prob.argmax(-1)
        for i, v in enumerate(self.count_vars):
            v.set(str(int((self.pred == i).sum())))
        n, e = len(self.pred), self.g["edge_index"].shape[1] // 2
        msg = (f"{os.path.basename(self.path)}  ·  {n} Flächen, {e} AAG-Kanten  ·  "
               f"STEP→AAG {self.t_aag * 1000:.0f} ms, Inferenz {t_inf * 1000:.0f} ms ({name})")
        title = "Vorhersage GNN" if name != "no_graph.pt" else "Vorhersage MLP (ohne Graph)"
        if self.truth is not None:
            ok = int((self.pred == self.truth).sum())
            title += f"  –  {ok}/{n} korrekt"
            wrong = np.where(self.pred != self.truth)[0]
            if len(wrong):
                msg += "  ·  falsch: Fläche " + ", ".join(map(str, wrong[:12])) + (" …" if len(wrong) > 12 else "")
        else:
            msg += "  ·  keine Ground Truth vorhanden"
        self.panels["pred"][2].set(title)
        self.status.set(msg)
        self.update_info()
        self.redraw(full=True)

    # ---- Darstellung

    def layout_panels(self):
        for f, _, _ in self.panels.values():
            f.pack_forget()
        keys = ["input", "pred"]
        if self.gt_var.get() and getattr(self, "truth", None) is not None:
            keys.append("gt")
        for k in keys:
            self.panels[k][0].pack(side="left", padx=6)
        if self.fid is not None:
            self.redraw()

    def redraw(self, full=False):
        if self.g is None or self.pred is None:
            return
        if full or self.fid is None:
            self.fid, self.shade = raster_ids(self.tris, self.tri_face, self.view, self.center, self.radius)
        n = len(self.g["faces"])
        colors = {"input": np.tile(INPUT_RGB, (n, 1)), "pred": PALETTE[self.pred]}
        if self.truth is not None:
            colors["gt"] = PALETTE[self.truth]
        for k, rgb in colors.items():
            ph = ImageTk.PhotoImage(compose(self.fid, self.shade, rgb, self.sel))
            lbl = self.panels[k][1]
            lbl.configure(image=ph)
            lbl.image = ph

    def schedule_redraw(self):
        if not self.redraw_pending:
            self.redraw_pending = True

            def go():
                self.redraw_pending = False
                self.redraw(full=True)
            self.root.after_idle(go)

    def reset_view(self):
        self.view = list(DEFAULT_VIEW)
        self.redraw(full=True)

    # ---- Maus

    def on_press(self, ev):
        self.drag = (ev.x, ev.y, False)

    def on_drag(self, ev):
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

    def on_release(self, ev):
        moved = self.drag is not None and self.drag[2]
        self.drag = None
        if moved or self.fid is None:
            return
        if 0 <= ev.y < SIZE and 0 <= ev.x < SIZE:
            f = int(self.fid[ev.y, ev.x])
            self.sel = None if f < 0 or f == self.sel else f
            self.update_info()
            self.redraw()

    def update_info(self):
        self.bars.delete("all")
        if self.sel is None or self.g is None:
            self.info_var.set("Klick auf eine Fläche in einer der Ansichten.")
            return
        i = self.sel
        x = self.g["x"][i]
        ftype = FACE_TYPES[int(np.argmax(x[:6]))]
        nb = len(set(self.g["edge_index"][1][self.g["edge_index"][0] == i].tolist()))
        lines = [f"Fläche {i}  ·  {ftype}",
                 f"Nachbarflächen im AAG: {nb}",
                 f"Vorhersage: {CLASSES[self.pred[i]]} ({self.prob[i].max() * 100:.1f} %)"]
        if self.truth is not None:
            ok = "✓" if self.truth[i] == self.pred[i] else "✗"
            lines.append(f"Ground Truth: {CLASSES[self.truth[i]]}  {ok}")
        self.info_var.set("\n".join(lines))
        w = 200
        for k, (name, col, p) in enumerate(zip(CLASSES, COLORS, self.prob[i])):
            y = k * 20 + 3
            self.bars.create_text(0, y + 7, text=name, anchor="w")
            self.bars.create_rectangle(95, y, 95 + w, y + 14, outline="#999")
            self.bars.create_rectangle(95, y, 95 + w * p, y + 14, fill=col, outline="")
            self.bars.create_text(95 + w + 6, y + 7, text=f"{p * 100:5.1f} %", anchor="w")


if __name__ == "__main__":
    root = tk.Tk()
    App(root, sys.argv[1] if len(sys.argv) > 1 else None)
    root.mainloop()
