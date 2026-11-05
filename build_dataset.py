"""Generate N synthetic parts, export STEP + AAG graph (npz) with per-face labels.

    python build_dataset.py --n 3000 --out data
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.Interface import Interface_Static

from aag.generate import make_part
from aag.graph import build_aag


def _work(args):
    seed, out, save_step = args
    try:
        part, labels = make_part(seed)
        g = build_aag(part)
        if len(labels) != len(g["x"]):
            return None
        if save_step:
            w = STEPControl_Writer()
            Interface_Static.SetCVal_s("write.step.schema", "AP214")
            w.Transfer(part, STEPControl_AsIs)
            w.Write(os.path.join(out, "step", f"part_{seed:05d}.step"))
        np.savez_compressed(os.path.join(out, "graphs", f"part_{seed:05d}.npz"),
                            x=g["x"], edge_index=g["edge_index"], edge_attr=g["edge_attr"],
                            y=np.asarray(labels, dtype=np.int64))
        return seed
    except Exception as e:  # noqa: BLE001 - skip broken booleans
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", default="data")
    ap.add_argument("--step_every", type=int, default=50, help="save every k-th part as STEP")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "graphs"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "step"), exist_ok=True)
    jobs = [(s, a.out, s % a.step_every == 0) for s in range(a.n)]
    with Pool() as pool:
        ok = [r for r in pool.imap_unordered(_work, jobs, chunksize=20) if r is not None]
    print(f"{len(ok)}/{a.n} parts written to {a.out}")
