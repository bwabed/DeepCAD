"""Generate N synthetic parts and save their AAG graphs (npz) with per-face labels.

    python build_dataset.py --n 4000 --out data

Output layout::

    <out>/graphs/part_00042.npz   x, edge_index, edge_attr, pos, axis (see aag/graph.py), y (class), inst (instance)
    <out>/step/part_00050.step    every k-th part also as STEP (for viewing / predict.py)

Part ``i`` is generated with seed ``i``, so the dataset is reproducible.
Parts run in parallel on all CPU cores; parts whose geometry fails are skipped.
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from aag.generate import make_part
from aag.graph import build_aag, split_instances


def _work(job: tuple[int, str, bool]) -> int | None:
    """Build and save one part (runs in a worker process).

    Parameters
    ----------
    job : tuple of (int, str, bool)
        ``(seed, out_dir, save_step)``.

    Returns
    -------
    int or None
        The seed on success, ``None`` if the part could not be built.
    """
    seed, out, save_step = job
    try:
        part, labels, instances = make_part(seed)
        g = build_aag(part)
        if len(labels) != len(g["x"]):  # sanity check: one label per graph node
            return None
        if save_step:
            writer = STEPControl_Writer()
            Interface_Static.SetCVal_s("write.step.schema", "AP214")
            writer.Transfer(part, STEPControl_AsIs)
            writer.Write(os.path.join(out, "step", f"part_{seed:05d}.step"))
        np.savez_compressed(
            os.path.join(out, "graphs", f"part_{seed:05d}.npz"),
            x=g["x"],
            edge_index=g["edge_index"],
            edge_attr=g["edge_attr"],
            pos=g["pos"],
            axis=g["axis"],
            y=np.asarray(labels, dtype=np.int64),
            # eine Instanz = eine zusammenhängende Bearbeitung
            inst=split_instances(np.asarray(instances, dtype=np.int64), g["edge_index"]),
        )
        return seed
    except (
        Exception
    ):  # noqa: BLE001 - OCC booleans occasionally fail; just skip that part
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--n", type=int, default=3000, help="number of parts (seeds 0..n-1)"
    )
    ap.add_argument("--out", default="data", help="output folder")
    ap.add_argument(
        "--step_every", type=int, default=50, help="save every k-th part as STEP"
    )
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "graphs"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "step"), exist_ok=True)
    jobs = [(seed, args.out, seed % args.step_every == 0) for seed in range(args.n)]
    with Pool() as pool:
        ok = [
            r for r in pool.imap_unordered(_work, jobs, chunksize=20) if r is not None
        ]
    print(f"{len(ok)}/{args.n} parts written to {args.out}")
