"""Train the GNN on the generated graphs.

    python train.py --data data --epochs 30            # full model
    python train.py --data data --no_graph             # ablation: MLP per face, no topology
    python train.py --data data --drop_convexity       # ablation: graph without convexity

The data is split *by part* (80/10/10, fixed seed), so faces of one part never
appear in two splits. The checkpoint with the best validation mIoU is saved to
``--out`` and finally evaluated on the test split; the test metrics are written
next to it as ``<out>_test.json``.

Reported metrics:

* face accuracy  - share of correctly classified faces,
* mIoU           - intersection-over-union per class, averaged over classes
                   (not dominated by the many stock faces),
* part accuracy  - share of parts where *every* face is correct.
"""

import argparse
import glob
import json
import random
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from aag.generate import CLASSES
from aag.graph import AAG, EDGE_DIM, NODE_DIM
from aag.model import AAGNetLite, collate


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
        One graph per file with ``x``, ``edge_index``, ``edge_attr`` and ``y``.
    """
    graphs: list[AAG] = []
    for f in files:
        g: AAG = dict(np.load(f))  # type: ignore[assignment]
        if drop_convexity:
            g["edge_attr"][:, :3] = 0.0
        graphs.append(g)
    return graphs


@torch.no_grad()
def evaluate(model: AAGNetLite, graphs: Sequence[AAG], bs: int = 64) -> dict[str, Any]:
    """Evaluate a model on labeled graphs.

    Parameters
    ----------
    model : AAGNetLite
        Model to evaluate; it is switched to eval mode.
    graphs : sequence of AAG
        Graphs with labels ``y``.
    bs : int, default 64
        Batch size (graphs per forward pass).

    Returns
    -------
    dict
        ``face_acc`` (float), ``miou`` (float), ``part_acc`` (float),
        ``iou`` (class name -> IoU) and ``confusion`` (nested list, rows =
        truth, columns = prediction).
    """
    model.eval()
    n_cls = len(CLASSES)
    conf = np.zeros(
        (n_cls, n_cls), dtype=np.int64
    )  # rows = truth, columns = prediction
    parts_ok = 0
    for i in range(0, len(graphs), bs):
        b = collate(graphs[i : i + bs])
        pred = model(b["x"], b["edge_index"], b["edge_attr"], b["batch"]).argmax(-1)
        np.add.at(conf, (b["y"].numpy(), pred.numpy()), 1)
        # Count wrong faces per part; a part is correct if that count is 0.
        wrong = 1 - (pred == b["y"]).float()
        n_graphs = int(b["batch"].max()) + 1
        wrong_per_part = torch.zeros(n_graphs).index_add_(0, b["batch"], wrong)
        parts_ok += int((wrong_per_part == 0).sum())
    acc = np.trace(conf) / conf.sum()
    # IoU = TP / (TP + FP + FN) = diag / (column sum + row sum - diag)
    iou = np.diag(conf) / (conf.sum(0) + conf.sum(1) - np.diag(conf) + 1e-9)
    return dict(
        face_acc=float(acc),
        miou=float(iou.mean()),
        part_acc=parts_ok / len(graphs),
        iou={c: round(float(v), 4) for c, v in zip(CLASSES, iou)},
        confusion=conf.tolist(),
    )


def main() -> None:
    """Parse the command line, train, keep the best checkpoint and evaluate it on the test split."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data", default="data", help="dataset folder from build_dataset.py"
    )
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32, help="batch size (parts per batch)")
    ap.add_argument(
        "--lr",
        type=float,
        default=2e-3,
        help="peak learning rate of the OneCycle schedule",
    )
    ap.add_argument(
        "--no_graph",
        action="store_true",
        help="ablation: ignore the graph (MLP per face)",
    )
    ap.add_argument(
        "--drop_convexity",
        action="store_true",
        help="ablation: zero out edge convexity",
    )
    ap.add_argument("--out", default="model.pt", help="checkpoint path")
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)

    # ---- Split by part (deterministic)
    files = sorted(glob.glob(f"{args.data}/graphs/*.npz"))
    random.Random(0).shuffle(files)
    n = len(files)
    train_files, val_files, test_files = (
        files[: int(0.8 * n)],
        files[int(0.8 * n) : int(0.9 * n)],
        files[int(0.9 * n) :],
    )
    train, val, test = (
        load(s, args.drop_convexity) for s in (train_files, val_files, test_files)
    )

    # ---- Class weights: sqrt of inverse frequency. Stock faces are far more
    # common than e.g. step faces; full inverse weighting would overcorrect.
    counts = np.bincount(
        np.concatenate([g["y"] for g in train]), minlength=len(CLASSES)
    )
    class_weights = torch.tensor(
        (counts.sum() / (len(CLASSES) * counts)) ** 0.5, dtype=torch.float32
    )

    model = AAGNetLite(NODE_DIM, EDGE_DIM, len(CLASSES), use_graph=not args.no_graph)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = (len(train) + args.bs - 1) // args.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, total_steps=args.epochs * steps_per_epoch
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"train/val/test = {len(train)}/{len(val)}/{len(test)} parts, params = {n_params:,}"
    )

    # ---- Training loop, keep the checkpoint with the best validation mIoU
    best_miou = -1.0
    for ep in range(args.epochs):
        model.train()
        random.shuffle(train)
        t0, total_loss = time.time(), 0.0
        for i in range(0, len(train), args.bs):
            b = collate(train[i : i + args.bs])
            logits = model(b["x"], b["edge_index"], b["edge_attr"], b["batch"])
            loss = F.cross_entropy(logits, b["y"], weight=class_weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()  # OneCycle steps per batch, not per epoch
            total_loss += loss.item()
        m = evaluate(model, val)
        if m["miou"] > best_miou:
            best_miou = m["miou"]
            torch.save(
                dict(state=model.state_dict(), use_graph=not args.no_graph), args.out
            )
        print(
            f"ep {ep:2d} loss {total_loss / (len(train) / args.bs):.4f} val acc {m['face_acc']:.4f} "
            f"mIoU {m['miou']:.4f} parts 100% {m['part_acc']:.3f} ({time.time() - t0:.0f}s)"
        )

    # ---- Final evaluation of the best checkpoint on the held-out test split
    model.load_state_dict(torch.load(args.out)["state"])
    m = evaluate(model, test)
    print(
        "TEST", json.dumps({k: v for k, v in m.items() if k != "confusion"}, indent=1)
    )
    with open(args.out.replace(".pt", "_test.json"), "w") as f:
        json.dump(m, f, indent=1)


if __name__ == "__main__":
    main()
