"""Train the GNN on the generated graphs.

    python train.py --data data --epochs 30            # full model
    python train.py --data data --no_graph             # ablation: MLP per face, no topology
    python train.py --data data --drop_convexity       # ablation: graph without convexity
    python train.py --data data --no_instance          # semantic segmentation only

The data is split *by part* (80/10/10, fixed seed), so faces of one part never
appear in two splits. The checkpoint with the best validation mIoU is saved to
``--out`` and finally evaluated on the test split; the test metrics are written
next to it as ``<out>_test.json``.

Reported metrics:

* face accuracy  - share of correctly classified faces,
* mIoU           - intersection-over-union per class, averaged over classes
                   (not dominated by the many stock faces),
* part accuracy  - share of parts where *every* face is correct.

If the dataset has instance labels (``inst``), the model also learns the
pairwise instance head (loss = CE + ``lambda_inst`` * BCE on face pairs whose
faces both belong to a feature; pairs of the same class but different
instances weigh ``hard_weight`` times more). Instances are formed by
average-linkage clustering (``aag.model.group_instances``). Instance metrics:

* inst P/R/F1     - a predicted instance is correct if its face set *and*
                    class exactly match a ground-truth instance,
* merged / split  - predicted instances containing faces of several true
                    instances, and true instances spread over several
                    predicted ones (counts; merging is the costlier error),
* pair F1         - "same instance" decision on feature/feature face pairs.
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
from aag.model import AAGNetLite, collate, group_instances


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


def instance_counts(
    y: np.ndarray,
    inst: np.ndarray,
    edge_index: np.ndarray,
    pred_inst: np.ndarray,
    pred_cls: np.ndarray,
) -> np.ndarray:
    """Instance matching of one part.

    Returns
    -------
    ndarray of int, shape (5,)
        ``[n_pred, n_true, n_correct, n_merged, n_split]``: ``n_merged``
        predicted instances contain faces of several true instances,
        ``n_split`` true instances are spread over several predicted ones
        (only faces that are features in both are considered).
    """
    truth = {}
    for k in range(inst.max() + 1):
        faces = np.where(inst == k)[0]
        if len(faces):
            truth[frozenset(faces.tolist())] = int(y[faces[0]])
    correct = 0
    for k in range(len(pred_cls)):
        key = frozenset(np.where(pred_inst == k)[0].tolist())
        if truth.get(key, -1) == pred_cls[k]:
            correct += 1
    both = (inst >= 0) & (pred_inst >= 0)
    merged = sum(len(set(inst[both & (pred_inst == k)])) > 1 for k in set(pred_inst[both]))
    split = sum(len(set(pred_inst[both & (inst == k)])) > 1 for k in set(inst[both]))
    return np.array([len(pred_cls), len(truth), correct, merged, split])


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
        truth, columns = prediction). With instance head additionally
        ``inst_precision``, ``inst_recall``, ``inst_f1``, ``merged``, ``split``
        and ``pair_f1``.
    """
    model.eval()
    n_cls = len(CLASSES)
    conf = np.zeros(
        (n_cls, n_cls), dtype=np.int64
    )  # rows = truth, columns = prediction
    parts_ok = 0
    with_inst = model.instance_head and "inst" in graphs[0]
    inst_counts = np.zeros(5, dtype=np.int64)
    pair_tp = pair_fp = pair_fn = 0
    for i in range(0, len(graphs), bs):
        chunk = graphs[i : i + bs]
        b = collate(chunk)
        logits, feat = model(
            b["x"], b["edge_index"], b["edge_attr"], b["batch"], return_features=True
        )
        pred = logits.argmax(-1)
        if with_inst:
            prob = torch.sigmoid(model.pair_logits(feat, b["pair_index"], b["pair_attr"]))
            m, same = b["pair_mask"], b["pair_same"] > 0.5
            pair_tp += int(((prob > 0.5) & same & m).sum())
            pair_fp += int(((prob > 0.5) & ~same & m).sum())
            pair_fn += int(((prob <= 0.5) & same & m).sum())
            pair_graph = b["batch"][b["pair_index"][0]].numpy()
            pidx, prob, pred_np = b["pair_index"].numpy(), prob.numpy(), pred.numpy()
            offset = 0
            for k, g in enumerate(chunk):
                n = len(g["x"])
                sel = pair_graph == k
                p_inst, p_cls = group_instances(
                    pred_np[offset : offset + n], pidx[:, sel] - offset, prob[sel],
                    edge_index=g["edge_index"],
                )
                inst_counts += instance_counts(g["y"], g["inst"], g["edge_index"], p_inst, p_cls)
                offset += n
        np.add.at(conf, (b["y"].numpy(), pred.numpy()), 1)
        # Count wrong faces per part; a part is correct if that count is 0.
        wrong = 1 - (pred == b["y"]).float()
        n_graphs = int(b["batch"].max()) + 1
        wrong_per_part = torch.zeros(n_graphs).index_add_(0, b["batch"], wrong)
        parts_ok += int((wrong_per_part == 0).sum())
    acc = np.trace(conf) / conf.sum()
    # IoU = TP / (TP + FP + FN) = diag / (column sum + row sum - diag)
    iou = np.diag(conf) / (conf.sum(0) + conf.sum(1) - np.diag(conf) + 1e-9)
    out: dict[str, Any] = dict(
        face_acc=float(acc),
        miou=float(iou.mean()),
        part_acc=parts_ok / len(graphs),
        iou={c: round(float(v), 4) for c, v in zip(CLASSES, iou)},
        confusion=conf.tolist(),
    )
    if with_inst:
        n_pred, n_true, n_ok, n_merged, n_split = inst_counts
        p, r = n_ok / max(n_pred, 1), n_ok / max(n_true, 1)
        out.update(
            inst_precision=float(p),
            inst_recall=float(r),
            inst_f1=float(2 * p * r / max(p + r, 1e-9)),
            merged=int(n_merged),
            split=int(n_split),
            pair_f1=float(2 * pair_tp / max(2 * pair_tp + pair_fp + pair_fn, 1)),
        )
    return out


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
    ap.add_argument(
        "--no_instance",
        action="store_true",
        help="train the semantic head only, even if the data has instance labels",
    )
    ap.add_argument(
        "--lambda_inst", type=float, default=1.0, help="weight of the instance loss"
    )
    ap.add_argument(
        "--hard_weight",
        type=float,
        default=5.0,
        help="loss weight of hard negative pairs (same class, different instance)",
    )
    ap.add_argument("--out", default="model.pt", help="checkpoint path")
    ap.add_argument(
        "--seed", type=int, default=0, help="seed for weights and batch order (the split stays fixed)"
    )
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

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

    use_inst = not args.no_instance and all("inst" in g and "pos" in g and "axis" in g for g in train)
    pos_weight = None
    if use_inst:
        # "Same instance" pairs are rare -> weight them up (neg/pos ratio, capped).
        b = collate(train)
        m = b["pair_mask"]
        n_pos = float(b["pair_same"][m].sum())
        pos_weight = torch.tensor(min(50.0, (float(m.sum()) - n_pos) / max(n_pos, 1.0)))
        print(f"instance head on, pos_weight {pos_weight:.2f}")

    model = AAGNetLite(
        NODE_DIM,
        EDGE_DIM,
        len(CLASSES),
        use_graph=not args.no_graph,
        instance_head=use_inst,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = (len(train) + args.bs - 1) // args.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, total_steps=args.epochs * steps_per_epoch
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"train/val/test = {len(train)}/{len(val)}/{len(test)} parts, params = {n_params:,}"
    )

    # ---- Training loop, keep the checkpoint with the best validation score
    # (mIoU, or the mean of mIoU and instance F1 with instance head)
    best_score = -1.0
    for ep in range(args.epochs):
        model.train()
        random.shuffle(train)
        t0, total_loss = time.time(), 0.0
        for i in range(0, len(train), args.bs):
            b = collate(train[i : i + args.bs])
            logits, feat = model(
                b["x"], b["edge_index"], b["edge_attr"], b["batch"], return_features=True
            )
            loss = F.cross_entropy(logits, b["y"], weight=class_weights)
            if use_inst:
                m = b["pair_mask"]
                pair_logits = model.pair_logits(
                    feat, b["pair_index"][:, m], b["pair_attr"][m]
                )
                # Hard negatives (same class, different instance) weigh more:
                # different-class pairs are trivially "different instance".
                weight = 1.0 + (args.hard_weight - 1.0) * b["pair_hard"][m].float()
                loss = loss + args.lambda_inst * F.binary_cross_entropy_with_logits(
                    pair_logits, b["pair_same"][m], weight=weight, pos_weight=pos_weight
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # avoids loss spikes
            opt.step()
            sched.step()  # OneCycle steps per batch, not per epoch
            total_loss += loss.item()
        m = evaluate(model, val)
        score = (m["miou"] + m["inst_f1"]) / 2 if use_inst else m["miou"]
        if score > best_score:
            best_score = score
            torch.save(
                dict(
                    state=model.state_dict(),
                    use_graph=not args.no_graph,
                    instance_head=use_inst,
                ),
                args.out,
            )
        inst_msg = (
            f" inst F1 {m['inst_f1']:.3f} merged {m['merged']} split {m['split']} pair F1 {m['pair_f1']:.3f}"
            if use_inst
            else ""
        )
        print(
            f"ep {ep:2d} loss {total_loss / (len(train) / args.bs):.4f} val acc {m['face_acc']:.4f} "
            f"mIoU {m['miou']:.4f} parts 100% {m['part_acc']:.3f}{inst_msg} ({time.time() - t0:.0f}s)"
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
