"""Find test parts with instance errors and export them as STEP for the GUI.

    python find_cases.py --model runs/instance.pt --n 20

Evaluates the model on the test split (same split as ``train.py``), lists the
parts with the most wrongly grouped feature instances and regenerates their
geometry (part ``i`` = seed ``i``) as ``data/cases/part_XXXXX.step``. The GUI
lists that folder and finds the labels in ``data/graphs/``.

Error types per ground-truth instance:

* merged  - its faces end up in a larger predicted instance,
* split   - its faces are spread over several predicted instances,
* class   - grouped correctly, but the majority class is wrong,
* other   - partly stock / partly mixed.
"""

import argparse
import glob
import os
import random
from collections import Counter

import numpy as np
import torch
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from aag.generate import CLASSES, make_part
from aag.model import collate, group_instances
from predict import load_model
from train import load


def instance_errors(
    y: np.ndarray, inst: np.ndarray, pred_inst: np.ndarray, pred_cls: np.ndarray
) -> list[tuple[str, str]]:
    """Classify the errors of one part.

    Returns
    -------
    list of (error type, class name)
        One entry per wrongly predicted ground-truth instance.
    """
    errors = []
    for k in range(inst.max() + 1):
        faces = set(np.where(inst == k)[0].tolist())
        if not faces:
            continue
        cls = CLASSES[y[min(faces)]]
        ids = {int(pred_inst[f]) for f in faces}
        if len(ids) == 1 and -1 not in ids:
            pk = ids.pop()
            p_faces = set(np.where(pred_inst == pk)[0].tolist())
            if p_faces == faces:
                if pred_cls[pk] != y[min(faces)]:
                    errors.append(("class", cls))
            else:
                errors.append(("merged", cls))
        elif -1 not in ids:
            errors.append(("split", cls))
        else:
            errors.append(("other", cls))
    return errors


def main() -> None:
    """Parse arguments, evaluate, export the worst parts."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default="runs/instance.pt", help="checkpoint with instance head")
    ap.add_argument("--data", default="data", help="dataset folder from build_dataset.py")
    ap.add_argument("--n", type=int, default=20, help="number of parts to export")
    ap.add_argument("--out", default=os.path.join("data", "cases"), help="output folder")
    args = ap.parse_args()

    files = sorted(glob.glob(f"{args.data}/graphs/*.npz"))
    random.Random(0).shuffle(files)  # same split as train.py
    test_files = files[int(0.9 * len(files)) :]
    model = load_model(args.model)
    if not model.instance_head:
        raise SystemExit(f"{args.model} has no instance head")

    found = []
    totals: Counter[tuple[str, str]] = Counter()
    with torch.no_grad():
        for f, g in zip(test_files, load(test_files)):
            b = collate([g])
            logits, feat = model(
                b["x"], b["edge_index"], b["edge_attr"], b["batch"], return_features=True
            )
            prob = torch.sigmoid(model.pair_logits(feat, b["pair_index"], b["pair_attr"]))
            pred_inst, pred_cls = group_instances(
                logits.argmax(-1).numpy(), b["pair_index"].numpy(), prob.numpy(),
                edge_index=g["edge_index"],
            )
            errs = instance_errors(g["y"], g["inst"], pred_inst, pred_cls)
            totals.update(errs)
            if errs:
                found.append((len(errs), os.path.basename(f), errs))

    print(f"{len(found)}/{len(test_files)} test parts with instance errors")
    for (kind, cls), n in totals.most_common():
        print(f"  {n:3d}  {kind:6s} {cls}")

    os.makedirs(args.out, exist_ok=True)
    found.sort(key=lambda t: -t[0])
    print(f"\nexported to {args.out}:")
    Interface_Static.SetCVal_s("write.step.schema", "AP214")
    for n_err, name, errs in found[: args.n]:
        stem = os.path.splitext(name)[0]
        seed = int(stem.split("_")[1])
        part, _, _ = make_part(seed)
        writer = STEPControl_Writer()
        writer.Transfer(part, STEPControl_AsIs)
        writer.Write(os.path.join(args.out, stem + ".step"))
        summary = ", ".join(f"{k} {c}" for k, c in errs)
        print(f"  {stem}.step  {n_err} errors: {summary}")


if __name__ == "__main__":
    main()
