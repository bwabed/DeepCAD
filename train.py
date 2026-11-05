"""Train the GNN on the generated graphs (split by part -> no data leakage).

    python train.py --data data --epochs 30            # full model
    python train.py --data data --no_graph             # ablation: MLP per face, no topology
    python train.py --data data --drop_convexity       # ablation: graph without convexity
"""
import argparse
import glob
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from aag.generate import CLASSES
from aag.graph import NODE_DIM, EDGE_DIM
from aag.model import AAGNetLite, collate


def load(files, drop_convexity=False):
    gs = []
    for f in files:
        d = dict(np.load(f))
        if drop_convexity:
            d["edge_attr"][:, :3] = 0.0
        gs.append(d)
    return gs


@torch.no_grad()
def evaluate(model, graphs, bs=64):
    model.eval()
    conf = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    part_ok = 0
    for i in range(0, len(graphs), bs):
        b = collate(graphs[i:i + bs])
        pred = model(b["x"], b["edge_index"], b["edge_attr"], b["batch"]).argmax(-1)
        np.add.at(conf, (b["y"].numpy(), pred.numpy()), 1)
        ok = (pred == b["y"]).float()
        part_ok += int((torch.zeros(int(b["batch"].max()) + 1).index_add_(0, b["batch"], 1 - ok) == 0).sum())
    acc = np.trace(conf) / conf.sum()
    iou = np.diag(conf) / (conf.sum(0) + conf.sum(1) - np.diag(conf) + 1e-9)
    return dict(face_acc=float(acc), miou=float(iou.mean()), part_acc=part_ok / len(graphs),
                iou={c: round(float(v), 4) for c, v in zip(CLASSES, iou)}, confusion=conf.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--no_graph", action="store_true")
    ap.add_argument("--drop_convexity", action="store_true")
    ap.add_argument("--out", default="model.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)

    files = sorted(glob.glob(f"{a.data}/graphs/*.npz"))
    random.Random(0).shuffle(files)
    n = len(files)
    tr, va, te = files[:int(.8 * n)], files[int(.8 * n):int(.9 * n)], files[int(.9 * n):]
    tr, va, te = (load(s, a.drop_convexity) for s in (tr, va, te))

    counts = np.bincount(np.concatenate([g["y"] for g in tr]), minlength=len(CLASSES))
    w = torch.tensor((counts.sum() / (len(CLASSES) * counts)) ** 0.5, dtype=torch.float32)

    model = AAGNetLite(NODE_DIM, EDGE_DIM, len(CLASSES), use_graph=not a.no_graph)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * ((len(tr) + a.bs - 1) // a.bs))
    print(f"train/val/test = {len(tr)}/{len(va)}/{len(te)} parts, params = {sum(p.numel() for p in model.parameters()):,}")

    best = -1
    for ep in range(a.epochs):
        model.train()
        random.shuffle(tr)
        t0, tot = time.time(), 0.0
        for i in range(0, len(tr), a.bs):
            b = collate(tr[i:i + a.bs])
            loss = F.cross_entropy(model(b["x"], b["edge_index"], b["edge_attr"], b["batch"]), b["y"], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        m = evaluate(model, va)
        if m["miou"] > best:
            best = m["miou"]
            torch.save(dict(state=model.state_dict(), use_graph=not a.no_graph), a.out)
        print(f"ep {ep:2d} loss {tot / (len(tr) / a.bs):.4f} val acc {m['face_acc']:.4f} mIoU {m['miou']:.4f} "
              f"parts 100% {m['part_acc']:.3f} ({time.time() - t0:.0f}s)")

    model.load_state_dict(torch.load(a.out)["state"])
    m = evaluate(model, te)
    print("TEST", json.dumps({k: v for k, v in m.items() if k != "confusion"}, indent=1))
    json.dump(m, open(a.out.replace(".pt", "_test.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
