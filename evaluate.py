"""Evaluate trained models and compare training runs.

    python evaluate.py runs/20261201-1430_base              # test split of one run
    python evaluate.py runs/2026*                           # several runs
    python evaluate.py --model runs/instance.pt --out runs/eval_instance   # old checkpoint
    python evaluate.py --summary runs/2026*                 # one table over all runs

Evaluating a run writes into ``<run>/<split>/`` (default ``test``):

* ``metrics.csv``    metric, value and 95 % bootstrap interval over the parts,
* ``per_class.csv``  precision, recall, IoU, F1 per class; with instance head
                     also instance F1 and PQ/SQ/RQ per class,
* ``confusion.csv``  confusion matrix (counts, rows = truth),
* ``confusion.png``  the same, normalized per row,
* ``strata.csv``     the main metrics per subgroup: panel / block, number of
                     features (0, 1-2, 3-5, 6+), features touching each other or not,
* ``parts.csv``      one row per part (wrong faces, instance errors, ...), to
                     look for hard cases.

The metrics are defined in ``aag/metrics.py``. ``--summary`` collects
``config.json`` and ``test/metrics.csv`` of the given runs into
``summary.csv`` (one row per run) and ``summary_grouped.csv`` (runs that
differ only in ``seed`` pooled: mean and standard deviation per metric), both
in ``--out`` (default ``runs/``).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from aag import metrics as M
from aag.generate import CLASSES, PANEL_FRACTION
from aag.graph import AAG
from aag.model import INSTANCE_THRESHOLD, AAGNetLite, collate, group_instances

#: Metrics shown in the console, the strata table and the summary.
MAIN_METRICS = (
    "face_acc", "miou", "macro_f1", "part_acc", "ece",
    "inst_f1", "inst_precision", "inst_recall", "pq", "sq", "rq",
    "merged", "split", "part_inst_acc", "pair_f1",
)


# ---------------------------------------------------------------------------
# Data


def split_files(data: str) -> tuple[list[str], list[str], list[str]]:
    """Split the dataset by part, 80/10/10, always with the same shuffle (seed 0).

    Returns
    -------
    train, val, test : list of str
        Paths of the ``.npz`` graphs.
    """
    files = sorted(glob.glob(os.path.join(data, "graphs", "*.npz")))
    if not files:
        raise SystemExit(f"no graphs in {data}/graphs, run build_dataset.py first")
    random.Random(0).shuffle(files)
    n = len(files)
    return files[: int(0.8 * n)], files[int(0.8 * n) : int(0.9 * n)], files[int(0.9 * n) :]


def load(files: Sequence[str], drop_convexity: bool = False) -> list[AAG]:
    """Load graphs from dataset ``.npz`` files.

    Parameters
    ----------
    files : sequence of str
        Paths written by ``build_dataset.py``.
    drop_convexity : bool, default False
        Zero out the convexity one-hot (edge attributes 0..2) for the ablation study.

    Returns
    -------
    list of AAG
        One graph per file with ``x``, ``edge_index``, ``edge_attr``, ``y``, ...
    """
    graphs: list[AAG] = []
    for f in files:
        g: AAG = dict(np.load(f))  # type: ignore[assignment]
        if drop_convexity:
            g["edge_attr"][:, :3] = 0.0
        graphs.append(g)
    return graphs


def part_meta(path: str, g: AAG) -> dict[str, Any]:
    """Descriptive properties of one part, used for the subgroups.

    ``panel`` is recomputed from the seed in the file name: ``make_part``
    decides panel vs. block with the first random number.
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    seed = int(stem.split("_")[-1])
    inst = g.get("inst")
    n_feat, touching = 0, False
    if inst is not None:
        n_feat = len(np.unique(inst[inst >= 0]))
        a, b = inst[g["edge_index"][0]], inst[g["edge_index"][1]]
        touching = bool(((a >= 0) & (b >= 0) & (a != b)).any())
    return dict(
        part=stem,
        panel=random.Random(seed).random() < PANEL_FRACTION,
        n_faces=len(g["y"]),
        n_features=n_feat,
        touching=touching,
    )


# ---------------------------------------------------------------------------
# Loss (shared with train.py, so that validation and training loss are comparable)


@dataclass
class LossConfig:
    """Loss weights, see ``train.py``."""

    class_weights: torch.Tensor
    pos_weight: torch.Tensor | None = None
    lambda_inst: float = 1.0
    hard_weight: float = 5.0


def compute_loss(
    model: AAGNetLite, b: dict[str, Any], cfg: LossConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward pass of a batch and its loss.

    Returns
    -------
    loss, ce, inst_loss : Tensor
        Total loss = ce + lambda_inst * inst_loss (``inst_loss`` = 0 without instance head).
    logits, features : Tensor
        Model outputs, for the metrics.
    """
    logits, feat = model(
        b["x"], b["edge_index"], b["edge_attr"], b["batch"], return_features=True
    )
    ce = F.cross_entropy(logits, b["y"], weight=cfg.class_weights)
    inst_loss = torch.zeros(())
    if model.instance_head and "pair_mask" in b:
        m = b["pair_mask"]
        if m.any():
            pair_logits = model.pair_logits(feat, b["pair_index"][:, m], b["pair_attr"][m])
            # Hard negatives (same class, different instance) weigh more:
            # different-class pairs are trivially "different instance".
            weight = 1.0 + (cfg.hard_weight - 1.0) * b["pair_hard"][m].float()
            inst_loss = F.binary_cross_entropy_with_logits(
                pair_logits, b["pair_same"][m], weight=weight, pos_weight=cfg.pos_weight
            )
    return ce + cfg.lambda_inst * inst_loss, ce, inst_loss, logits, feat


# ---------------------------------------------------------------------------
# Running the model


@torch.no_grad()
def run_model(
    model: AAGNetLite,
    graphs: Sequence[AAG],
    bs: int = 64,
    loss_cfg: LossConfig | None = None,
    threshold: float | None = None,
) -> tuple[list[M.PartCounts], dict[str, float]]:
    """Predict all graphs and count per part what the metrics need.

    Parameters
    ----------
    model : AAGNetLite
        Switched to eval mode.
    graphs : sequence of AAG
        Labeled graphs.
    bs : int, default 64
        Graphs per forward pass.
    loss_cfg : LossConfig, optional
        If given, the loss is averaged over the batches as in training.
    threshold : float, optional
        Grouping threshold; default ``model.threshold`` or ``INSTANCE_THRESHOLD``.

    Returns
    -------
    counts : list of PartCounts
        One entry per graph, in order.
    losses : dict
        ``loss``, ``ce``, ``inst`` (empty without ``loss_cfg``).
    """
    model.eval()
    if threshold is None:
        threshold = getattr(model, "threshold", INSTANCE_THRESHOLD)
    with_inst = model.instance_head and "inst" in graphs[0]
    counts: list[M.PartCounts] = []
    loss_sum = np.zeros(3)
    n_batches = 0
    for i in range(0, len(graphs), bs):
        chunk = graphs[i : i + bs]
        b = collate(chunk)
        if loss_cfg is not None:
            loss, ce, il, logits, feat = compute_loss(model, b, loss_cfg)
            loss_sum += [loss.item(), ce.item(), il.item()]
            n_batches += 1
        else:
            logits, feat = model(
                b["x"], b["edge_index"], b["edge_attr"], b["batch"], return_features=True
            )
        prob = torch.softmax(logits, -1).numpy()
        if with_inst:
            pair_prob = torch.sigmoid(
                model.pair_logits(feat, b["pair_index"], b["pair_attr"])
            ).numpy()
            pair_graph = b["batch"][b["pair_index"][0]].numpy()
            pidx = b["pair_index"].numpy()
            mask, same = b["pair_mask"].numpy(), b["pair_same"].numpy() > 0.5
        offset = 0
        for k, g in enumerate(chunk):
            n = len(g["x"])
            p = prob[offset : offset + n]
            if with_inst:
                sel = pair_graph == k
                p_inst, p_cls = group_instances(
                    p.argmax(1), pidx[:, sel] - offset, pair_prob[sel],
                    threshold=threshold, edge_index=g["edge_index"],
                )
                ms = sel & mask
                counts.append(M.part_counts(
                    g["y"], p, g["inst"], p_inst, p_cls, same[ms], pair_prob[ms]
                ))
            else:
                counts.append(M.part_counts(g["y"], p))
            offset += n
    losses = {}
    if n_batches:
        losses = dict(zip(("loss", "ce", "inst"), (loss_sum / n_batches).tolist()))
    return counts, losses


def evaluate(
    model: AAGNetLite, graphs: Sequence[AAG], bs: int = 64,
    loss_cfg: LossConfig | None = None, threshold: float | None = None,
) -> dict[str, float]:
    """Scalar metrics (and losses, with ``loss_cfg``) on a set of graphs."""
    counts, losses = run_model(model, graphs, bs, loss_cfg, threshold)
    return {**M.compute(M.CountTable.stack(counts)), **losses}


@torch.no_grad()
def time_per_part(model: AAGNetLite, graphs: Sequence[AAG], threshold: float | None = None) -> float:
    """Mean inference time in ms per part (one part per forward pass, incl.
    pair attributes and grouping; without building the AAG from the B-Rep)."""
    model.eval()
    if threshold is None:
        threshold = getattr(model, "threshold", INSTANCE_THRESHOLD)
    t0 = time.perf_counter()
    for g in graphs:
        b = collate([g])
        logits, feat = model(
            b["x"], b["edge_index"], b["edge_attr"], b["batch"], return_features=True
        )
        if model.instance_head:
            prob = torch.sigmoid(model.pair_logits(feat, b["pair_index"], b["pair_attr"]))
            group_instances(
                logits.argmax(-1).numpy(), b["pair_index"].numpy(), prob.numpy(),
                threshold=threshold, edge_index=g["edge_index"],
            )
    return 1000 * (time.perf_counter() - t0) / len(graphs)


# ---------------------------------------------------------------------------
# Report


def _write_csv(path: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([_fmt(v) for v in r])


def _fmt(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:.6g}"
    return v


def strata(metas: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Boolean masks of the subgroups, by name."""
    panel = np.array([m["panel"] for m in metas])
    nf = np.array([m["n_features"] for m in metas])
    touch = np.array([m["touching"] for m in metas])
    return {
        "all": np.ones(len(metas), dtype=bool),
        "panel": panel,
        "block": ~panel,
        "features 0": nf == 0,
        "features 1-2": (nf >= 1) & (nf <= 2),
        "features 3-5": (nf >= 3) & (nf <= 5),
        "features 6+": nf >= 6,
        "features touching": touch,
        "features not touching (>=2)": ~touch & (nf >= 2),
    }


def plot_confusion(conf: np.ndarray, path: str, title: str = "") -> None:
    """Row-normalized confusion matrix as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = conf / np.maximum(conf.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Vorhersage")
    ax.set_ylabel("Wahrheit")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if conf[i, j]:
                ax.text(j, i, f"{norm[i, j]:.2f}\n({conf[i, j]})", ha="center", va="center",
                        fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="Anteil der Zeile")
    ax.set_title(title or "Konfusionsmatrix (Flächen, pro Zeile normiert)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(
    out_dir: str,
    counts: Sequence[M.PartCounts],
    metas: Sequence[dict[str, Any]],
    n_boot: int = 1000,
    extra: dict[str, float] | None = None,
) -> dict[str, float]:
    """Write all metric files (see module docstring) and return the scalar metrics."""
    os.makedirs(out_dir, exist_ok=True)
    table = M.CountTable.stack(counts)
    result = M.compute(table)
    ci = M.bootstrap(table, n_boot) if n_boot else {}
    rows = [(k, v, *ci.get(k, (np.nan, np.nan))) for k, v in result.items()]
    rows += [(k, v, np.nan, np.nan) for k, v in (extra or {}).items()]
    _write_csv(os.path.join(out_dir, "metrics.csv"), ("metric", "value", "ci_low", "ci_high"), rows)

    sums = table.weighted(np.ones(len(table)))
    cls = M.per_class(sums, table.has_inst)
    keys = list(cls)
    _write_csv(
        os.path.join(out_dir, "per_class.csv"),
        ("class", *keys),
        [(c, *(cls[k][i] for k in keys)) for i, c in enumerate(CLASSES)],
    )
    conf = sums["conf"].astype(np.int64)
    _write_csv(
        os.path.join(out_dir, "confusion.csv"),
        ("truth \\ prediction", *CLASSES),
        [(c, *conf[i]) for i, c in enumerate(CLASSES)],
    )
    plot_confusion(conf, os.path.join(out_dir, "confusion.png"))

    cols = [k for k in MAIN_METRICS if k in result]
    srows = []
    for name, mask in strata(metas).items():
        if mask.any():
            r = M.compute(table.subset(mask))
            srows.append((name, int(mask.sum()), *(r[k] for k in cols)))
    _write_csv(os.path.join(out_dir, "strata.csv"), ("stratum", "n_parts", *cols), srows)

    prow = []
    for m, c in zip(metas, counts):
        ic = c.inst_cls.sum(0)
        prow.append((
            m["part"], int(m["panel"]), m["n_faces"], m["n_features"], int(m["touching"]),
            int(c.conf.sum() - np.trace(c.conf)),
            int(ic[0]), int(ic[1]), int(ic[2]), int(c.inst_err[0]), int(c.inst_err[1]),
        ))
    _write_csv(
        os.path.join(out_dir, "parts.csv"),
        ("part", "panel", "n_faces", "n_features", "touching", "wrong_faces",
         "pred_instances", "true_instances", "correct_instances", "merged", "split"),
        prow,
    )
    return {**result, **(extra or {})}


def print_metrics(result: dict[str, float]) -> None:
    """Short console summary."""
    for k in (*MAIN_METRICS, "ms_per_part"):
        if k in result:
            print(f"  {k:15s} {result[k]:.4f}")


# ---------------------------------------------------------------------------
# Evaluating checkpoints and runs


def load_model(path: str) -> AAGNetLite:
    """Load a checkpoint (see ``predict.load_model``) and attach its grouping threshold."""
    from predict import load_model as _load

    model = _load(path)
    ckpt = torch.load(path, map_location="cpu")
    model.threshold = ckpt.get("threshold", INSTANCE_THRESHOLD)  # type: ignore[attr-defined]
    return model


def evaluate_checkpoint(
    model_path: str,
    out_dir: str,
    data: str = "data",
    split: str = "test",
    drop_convexity: bool = False,
    threshold: float | None = None,
    n_boot: int = 1000,
    timing: bool = True,
) -> dict[str, float]:
    """Evaluate one checkpoint on a split and write the report to ``out_dir``."""
    files = dict(zip(("train", "val", "test"), split_files(data)))[split]
    graphs = load(files, drop_convexity)
    model = load_model(model_path)
    counts, _ = run_model(model, graphs, threshold=threshold)
    metas = [part_meta(f, g) for f, g in zip(files, graphs)]
    extra = {"ms_per_part": time_per_part(model, graphs, threshold)} if timing else {}
    return write_report(out_dir, counts, metas, n_boot, extra)


def read_metrics(path: str) -> dict[str, float]:
    """Read a ``metrics.csv`` (metric -> value)."""
    with open(path, encoding="utf-8") as f:
        return {r["metric"]: float(r["value"]) if r["value"] else np.nan for r in csv.DictReader(f)}


#: Config entries that do not define the experiment (ignored when pooling seeds).
_RUN_SPECIFIC = {"seed", "name", "run_dir", "runs", "started", "finished", "duration_min",
                 "best_epoch", "git_commit", "git_dirty", "best_val_score", "n_boot",
                 "torch_version"}


def summarize(run_dirs: Sequence[str], out: str, split: str = "test") -> None:
    """Collect config and metrics of several runs into two CSV files."""
    rows = []
    for d in run_dirs:
        cfg_path, met_path = os.path.join(d, "config.json"), os.path.join(d, split, "metrics.csv")
        if not (os.path.exists(cfg_path) and os.path.exists(met_path)):
            print(f"skipped {d} (no config.json or {split}/metrics.csv)")
            continue
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        cfg = {k: v for k, v in cfg.items() if not isinstance(v, (list, dict))}
        rows.append(({**cfg, "run_dir": d}, read_metrics(met_path)))
    if not rows:
        raise SystemExit("no evaluated runs found")
    os.makedirs(out, exist_ok=True)

    cfg_keys = list(dict.fromkeys(k for c, _ in rows for k in c))
    met_keys = list(dict.fromkeys(k for _, m in rows for k in m))
    _write_csv(
        os.path.join(out, "summary.csv"),
        (*cfg_keys, *met_keys),
        [(*(c.get(k, "") for k in cfg_keys), *(m.get(k, np.nan) for k in met_keys)) for c, m in rows],
    )

    # Pool runs whose experiment-defining config is identical (i.e. differing only in the seed).
    exp_keys = [k for k in cfg_keys if k not in _RUN_SPECIFIC]
    groups: dict[tuple, list[dict[str, float]]] = {}
    for c, m in rows:
        groups.setdefault(tuple(str(c.get(k, "")) for k in exp_keys), []).append(m)
    varying = [i for i, k in enumerate(exp_keys) if len({g[i] for g in groups}) > 1]
    grows = []
    for key, ms in groups.items():
        stats = []
        for k in met_keys:
            v = np.array([m.get(k, np.nan) for m in ms])
            stats += [np.nanmean(v), np.nanstd(v, ddof=1) if len(v) > 1 else np.nan]
        grows.append((*(key[i] for i in varying), len(ms), *stats))
    header = [exp_keys[i] for i in varying] + ["n_runs"]
    header += [s for k in met_keys for s in (f"{k}_mean", f"{k}_std")]
    _write_csv(os.path.join(out, "summary_grouped.csv"), header, grows)
    print(f"{len(rows)} runs, {len(groups)} configurations -> {out}/summary.csv, summary_grouped.csv")
    if varying:
        print("differing hyperparameters:", ", ".join(exp_keys[i] for i in varying))


def main() -> None:
    """Command line, see module docstring."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("runs", nargs="*", help="run folders from train.py (with model.pt and config.json)")
    ap.add_argument("--model", help="evaluate a single checkpoint instead of run folders")
    ap.add_argument("--out", help="output folder (default: <run>/<split>, with --summary: runs/)")
    ap.add_argument("--data", default=None, help="dataset folder (default: from config.json, else data)")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--threshold", type=float, default=None, help="override the grouping threshold")
    ap.add_argument("--n_boot", type=int, default=1000, help="bootstrap samples (0 = no intervals)")
    ap.add_argument("--no_timing", action="store_true", help="skip the inference time measurement")
    ap.add_argument("--drop_convexity", action="store_true",
                    help="for --model: checkpoint was trained without convexity")
    ap.add_argument("--summary", action="store_true", help="only collect the metrics of the given runs")
    args = ap.parse_args()

    if args.summary:
        summarize(args.runs, args.out or "runs", args.split)
        return
    if args.model:
        out = args.out or os.path.splitext(args.model)[0] + f"_{args.split}"
        jobs = [(args.model, out, args.data or "data", args.drop_convexity)]
    else:
        if not args.runs:
            ap.error("give run folders or --model")
        jobs = []
        for d in args.runs:
            cfg_path = os.path.join(d, "config.json")
            cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
            jobs.append((
                os.path.join(d, "model.pt"),
                args.out if args.out and len(args.runs) == 1 else os.path.join(d, args.split),
                args.data or cfg.get("data", "data"),
                cfg.get("drop_convexity", False),
            ))
    for model_path, out, data, drop in jobs:
        print(f"{model_path} on {args.split} -> {out}")
        r = evaluate_checkpoint(model_path, out, data, args.split, drop, args.threshold,
                                args.n_boot, not args.no_timing)
        print_metrics(r)


if __name__ == "__main__":
    main()
