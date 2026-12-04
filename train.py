"""Train the GNN on the generated graphs.

    python train.py --name base                          # full model
    python train.py --name no_graph --no_graph           # ablation: MLP per face, no topology
    python train.py --name no_convexity --drop_convexity # ablation: graph without convexity
    python train.py --name semantic --no_instance        # semantic segmentation only
    python train.py --name dim128 --dim 128 --seed 1     # hyperparameter test

Every run gets its own folder ``<runs>/<date>-<time>_<name>/`` with

* ``config.json``         all hyperparameters plus derived values (parameter
                          count, split sizes, loss weights, git commit, duration,
                          best epoch),
* ``train.log``           console output,
* ``history.csv``         per epoch: learning rate, training and validation
                          loss (total, CE, instance), validation metrics, time,
* ``learning_curves.png`` the same as plots (updated after every epoch),
* ``model.pt``            checkpoint with the best validation score
                          (mIoU, or the mean of mIoU and instance F1 with instance head),
* ``test/``               evaluation of that checkpoint on the test split
                          (CSV files and confusion matrix, see ``evaluate.py``).

Compare runs with ``python evaluate.py --summary runs/2026*``.

The data is split *by part* (80/10/10, fixed seed), so faces of one part never
appear in two splits. ``--seed`` only changes weights and batch order.

If the dataset has instance labels (``inst``), the model also learns the
pairwise instance head (loss = CE + ``lambda_inst`` * BCE on face pairs whose
faces both belong to a feature; pairs of the same class but different
instances weigh ``hard_weight`` times more). Instances are formed by
average-linkage clustering (``aag.model.group_instances``). The metrics are
described in ``aag/metrics.py``.
"""

import argparse
import csv
import datetime
import json
import os
import random
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

from aag.generate import CLASSES
from aag.graph import EDGE_DIM, NODE_DIM
from aag.model import INSTANCE_THRESHOLD, AAGNetLite, collate
from evaluate import (
    LossConfig,
    compute_loss,
    evaluate,
    load,
    part_meta,
    print_metrics,
    run_model,
    split_files,
    time_per_part,
    write_report,
)

__all__ = ["load"]  # find_cases.py imports load from here

#: Columns of history.csv besides epoch, lr and time.
HISTORY_METRICS = ("face_acc", "miou", "part_acc", "inst_f1", "pq", "pair_f1", "merged", "split")


def git_info() -> tuple[str, bool]:
    """Current commit and whether the working tree has uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True,
        ).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "", False


class Logger:
    """Print to the console and append to ``train.log``."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __call__(self, msg: str) -> None:
        print(msg, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def plot_history(history: list[dict[str, Any]], path: str, best_epoch: int) -> None:
    """Learning curves: loss, semantic and instance validation metrics, learning rate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]

    def col(k: str) -> list[float]:
        return [h.get(k, np.nan) for h in history]

    has_inst = not np.isnan(col("val_inst_f1")).all()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    ax = axes[0, 0]
    ax.plot(ep, col("train_loss"), label="Train", color="C0")
    ax.plot(ep, col("val_loss"), label="Validierung", color="C1")
    if has_inst:
        ax.plot(ep, col("train_ce"), "--", color="C0", alpha=0.6, label="Train CE")
        ax.plot(ep, col("val_ce"), "--", color="C1", alpha=0.6, label="Val CE")
        ax.plot(ep, col("train_inst"), ":", color="C0", alpha=0.6, label="Train Instanz")
        ax.plot(ep, col("val_inst"), ":", color="C1", alpha=0.6, label="Val Instanz")
    ax.set_yscale("log")
    ax.set_title("Loss")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for k, label in (("val_face_acc", "Face-Accuracy"), ("val_miou", "mIoU"), ("val_part_acc", "Teile 100 %")):
        ax.plot(ep, col(k), label=label)
    ax.set_title("Semantik (Validierung)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    if has_inst:
        for k, label in (("val_inst_f1", "Instanz-F1"), ("val_pq", "PQ"), ("val_pair_f1", "Paar-F1")):
            ax.plot(ep, col(k), label=label)
        ax.legend(fontsize=8, loc="lower left")
        ax2 = ax.twinx()
        ax2.plot(ep, col("val_merged"), color="C3", alpha=0.5, label="verschmolzen")
        ax2.plot(ep, col("val_split"), color="C4", alpha=0.5, label="zerteilt")
        ax2.set_ylabel("Anzahl")
        ax2.legend(fontsize=8, loc="lower right")
    ax.set_title("Instanzen (Validierung)")
    ax.set_xlabel("Epoche")

    ax = axes[1, 1]
    ax.plot(ep, col("lr"), color="C2")
    ax.set_title("Lernrate")
    ax.set_xlabel("Epoche")

    for a in axes.flat:
        a.axvline(best_epoch, color="grey", ls="--", lw=0.8)
        a.grid(alpha=0.3)
    fig.suptitle(f"{os.path.basename(os.path.dirname(path))}  (gestrichelt: bestes Modell, Epoche {best_epoch})")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_history(history: list[dict[str, Any]], path: str) -> None:
    """Write the epoch table as CSV."""
    keys = list(dict.fromkeys(k for h in history for k in h))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for h in history:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in h.items()})


def parse_args() -> argparse.Namespace:
    """Command line, see module docstring."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = ap.add_argument_group("run")
    g.add_argument("--name", default="run", help="short name, part of the run folder")
    g.add_argument("--runs", default="runs", help="parent folder of the run folders")
    g.add_argument("--data", default="data", help="dataset folder from build_dataset.py")
    g.add_argument("--seed", type=int, default=0,
                   help="seed for weights and batch order (the split stays fixed)")
    g.add_argument("--n_boot", type=int, default=1000,
                   help="bootstrap samples for the test intervals (0 = none)")

    g = ap.add_argument_group("optimization")
    g.add_argument("--epochs", type=int, default=30)
    g.add_argument("--bs", type=int, default=32, help="batch size (parts per batch)")
    g.add_argument("--lr", type=float, default=2e-3, help="peak learning rate of the OneCycle schedule")
    g.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay")
    g.add_argument("--grad_clip", type=float, default=1.0, help="max gradient norm (0 = off)")
    g.add_argument("--class_weight_power", type=float, default=0.5,
                   help="class weight = (inverse frequency)^power; 0 = unweighted, 1 = full inverse")

    g = ap.add_argument_group("model")
    g.add_argument("--dim", type=int, default=96, help="hidden size (edges use dim/2)")
    g.add_argument("--layers", type=int, default=7, help="message-passing layers (7 beat 5 and 9, see README)")
    g.add_argument("--emb_dim", type=int, default=32, help="size of the instance embedding")
    g.add_argument("--no_graph", action="store_true", help="ablation: ignore the graph (MLP per face)")
    g.add_argument("--drop_convexity", action="store_true", help="ablation: zero out edge convexity")

    g = ap.add_argument_group("instance head")
    g.add_argument("--no_instance", action="store_true",
                   help="train the semantic head only, even if the data has instance labels")
    g.add_argument("--lambda_inst", type=float, default=1.0, help="weight of the instance loss")
    g.add_argument("--hard_weight", type=float, default=5.0,
                   help="loss weight of hard negative pairs (same class, different instance)")
    g.add_argument("--threshold", type=float, default=INSTANCE_THRESHOLD,
                   help="grouping threshold of group_instances (validation and test)")
    return ap.parse_args()


def main() -> None:
    """Train, keep the best checkpoint, evaluate it on the test split."""
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    started = datetime.datetime.now()
    name = re.sub(r"[^\w.-]+", "_", args.name)
    run_dir = os.path.join(args.runs, f"{started:%Y%m%d-%H%M%S}_{name}")
    os.makedirs(run_dir)
    log = Logger(os.path.join(run_dir, "train.log"))
    log(f"run folder {run_dir}")
    log("command: " + " ".join(sys.argv))

    # ---- Split by part (deterministic)
    train_files, val_files, test_files = split_files(args.data)
    train, val, test = (load(s, args.drop_convexity) for s in (train_files, val_files, test_files))

    # ---- Class weights: inverse frequency ^ power. Stock faces are far more
    # common than e.g. step faces; full inverse weighting (power 1) would overcorrect.
    counts = np.bincount(np.concatenate([g["y"] for g in train]), minlength=len(CLASSES))
    class_weights = torch.tensor(
        (counts.sum() / (len(CLASSES) * np.maximum(counts, 1))) ** args.class_weight_power,
        dtype=torch.float32,
    )

    use_inst = not args.no_instance and all("inst" in g and "pos" in g and "axis" in g for g in train)
    pos_weight = None
    if use_inst:
        # "Same instance" pairs are rare -> weight them up (neg/pos ratio, capped).
        b = collate(train)
        m = b["pair_mask"]
        n_pos = float(b["pair_same"][m].sum())
        pos_weight = torch.tensor(min(50.0, (float(m.sum()) - n_pos) / max(n_pos, 1.0)))
        log(f"instance head on, pos_weight {float(pos_weight):.2f}")
    loss_cfg = LossConfig(class_weights, pos_weight, args.lambda_inst, args.hard_weight)

    model = AAGNetLite(
        NODE_DIM, EDGE_DIM, len(CLASSES),
        dim=args.dim, layers=args.layers, use_graph=not args.no_graph,
        instance_head=use_inst, emb_dim=args.emb_dim,
    )
    model.threshold = args.threshold  # type: ignore[attr-defined]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = (len(train) + args.bs - 1) // args.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_epoch)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"train/val/test = {len(train)}/{len(val)}/{len(test)} parts, params = {n_params:,}")

    commit, dirty = git_info()
    config: dict[str, Any] = dict(
        vars(args),
        run_dir=run_dir,
        started=started.isoformat(timespec="seconds"),
        git_commit=commit,
        git_dirty=dirty,
        torch_version=torch.__version__,
        instance_head=use_inst,
        n_params=n_params,
        n_train=len(train), n_val=len(val), n_test=len(test),
        pos_weight=None if pos_weight is None else round(float(pos_weight), 4),
        class_weights={c: round(float(w), 4) for c, w in zip(CLASSES, class_weights)},
        optimizer="AdamW", scheduler="OneCycleLR",
    )

    def save_config() -> None:
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=1)

    save_config()
    ckpt_path = os.path.join(run_dir, "model.pt")

    # ---- Training loop, keep the checkpoint with the best validation score
    history: list[dict[str, Any]] = []
    best_score, best_epoch = -1.0, 0
    for ep in range(args.epochs):
        model.train()
        random.shuffle(train)
        t0 = time.time()
        sums, n_batches = np.zeros(3), 0
        lr = opt.param_groups[0]["lr"]
        for i in range(0, len(train), args.bs):
            b = collate(train[i : i + args.bs])
            loss, ce, il, _, _ = compute_loss(model, b, loss_cfg)
            opt.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # avoids loss spikes
            opt.step()
            sched.step()  # OneCycle steps per batch, not per epoch
            sums += [loss.item(), ce.item(), il.item()]
            n_batches += 1
        tr = sums / n_batches
        m = evaluate(model, val, loss_cfg=loss_cfg)
        score = (m["miou"] + m["inst_f1"]) / 2 if use_inst else m["miou"]
        if score > best_score:
            best_score, best_epoch = score, ep
            torch.save(
                dict(
                    state=model.state_dict(), use_graph=not args.no_graph, instance_head=use_inst,
                    dim=args.dim, layers=args.layers, emb_dim=args.emb_dim,
                    threshold=args.threshold, drop_convexity=args.drop_convexity, epoch=ep,
                ),
                ckpt_path,
            )
        row: dict[str, Any] = dict(
            epoch=ep, lr=lr,
            train_loss=tr[0], train_ce=tr[1], train_inst=tr[2] if use_inst else np.nan,
            val_loss=m["loss"], val_ce=m["ce"], val_inst=m["inst"] if use_inst else np.nan,
        )
        row.update({f"val_{k}": m.get(k, np.nan) for k in HISTORY_METRICS})
        row["time_s"] = time.time() - t0
        history.append(row)
        write_history(history, os.path.join(run_dir, "history.csv"))
        plot_history(history, os.path.join(run_dir, "learning_curves.png"), best_epoch)
        inst_msg = (
            f" inst F1 {m['inst_f1']:.3f} PQ {m['pq']:.3f} merged {m['merged']:.0f} split {m['split']:.0f}"
            if use_inst else ""
        )
        log(
            f"ep {ep:2d} loss {tr[0]:.4f} val loss {m['loss']:.4f} acc {m['face_acc']:.4f} "
            f"mIoU {m['miou']:.4f} parts 100% {m['part_acc']:.3f}{inst_msg} ({row['time_s']:.0f}s)"
            + (" *" if best_epoch == ep else "")
        )

    # ---- Final evaluation of the best checkpoint on the held-out test split
    model.load_state_dict(torch.load(ckpt_path)["state"])
    counts, _ = run_model(model, test)
    metas = [part_meta(f, g) for f, g in zip(test_files, test)]
    result = write_report(
        os.path.join(run_dir, "test"), counts, metas, args.n_boot,
        extra={"ms_per_part": time_per_part(model, test)},
    )
    log(f"TEST (best epoch {best_epoch}):")
    print_metrics(result)
    with open(log.path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, indent=1) + "\n")

    finished = datetime.datetime.now()
    config.update(
        finished=finished.isoformat(timespec="seconds"),
        duration_min=round((finished - started).total_seconds() / 60, 2),
        best_epoch=best_epoch,
        best_val_score=round(best_score, 6),
    )
    save_config()
    log(f"done, results in {run_dir}")


if __name__ == "__main__":
    main()
