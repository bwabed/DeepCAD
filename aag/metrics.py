"""Evaluation metrics for semantic and instance segmentation of B-Rep faces.

Everything is computed from *per-part counts* (:class:`PartCounts`). Summing
the counts of any set of parts and turning the sums into metrics
(:func:`metrics_from_counts`) gives

* the metrics on the whole test split,
* the metrics on a subset (panels only, parts with many features, ...),
* bootstrap confidence intervals: resampling parts with replacement is a
  weighted sum of the per-part counts (:func:`bootstrap`).

Semantic metrics (per face):

* ``face_acc``   share of correctly classified faces (dominated by stock),
* ``miou``       mean intersection-over-union over all classes,
* ``macro_f1``   mean F1 over all classes,
* ``part_acc``   share of parts where every face is correct,
* ``ece``        expected calibration error of the class probabilities
                 (15 bins, |confidence - accuracy| weighted by bin size).

Instance metrics (per feature instance; stock faces form no instance):

* ``inst_precision/recall/f1``  a predicted instance is correct if its face
                 set *and* class exactly match a ground-truth instance,
* ``pq, sq, rq`` panoptic quality: a predicted and a true instance of the
                 same class match if their face sets have IoU > 0.5 (such a
                 match is unique). SQ = mean IoU of the matches, RQ = F1 of
                 the matches, PQ = SQ * RQ; averaged over the feature classes
                 present (classes without any true or predicted instance are
                 left out). Less strict than the exact F1: an instance that
                 misses one of ten faces still counts, with lower IoU,
* ``merged``     predicted instances containing faces of several true instances,
* ``split``      true instances spread over several predicted ones,
* ``part_inst_acc``  share of parts whose instances are all exactly right,
* ``pair_f1``    F1 of the pairwise "same instance" decision (p > 0.5) on
                 face pairs where both faces are features.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

#: Number of confidence bins for the expected calibration error.
ECE_BINS = 15
#: IoU above which a predicted and a true instance match (panoptic quality).
PQ_IOU = 0.5


@dataclass
class PartCounts:
    """Additive counts of one part, see the module docstring.

    Attributes
    ----------
    conf : ndarray of int, shape (n_classes, n_classes)
        Confusion matrix of the faces (rows = truth, columns = prediction).
    calib : ndarray of float, shape (ECE_BINS, 3)
        Per confidence bin: number of faces, sum of confidences, number correct.
    inst_cls : ndarray of float, shape (n_classes, 7)
        Per class: predicted instances, true instances, exactly correct ones,
        PQ true positives, sum of their IoU, PQ false positives, PQ false negatives.
    inst_err : ndarray of int, shape (2,)
        ``[merged, split]``.
    pairs : ndarray of int, shape (3,)
        ``[tp, fp, fn]`` of the pairwise "same instance" decision.
    has_inst : bool
        Whether instance counts were computed (model with instance head).
    """

    conf: np.ndarray
    calib: np.ndarray
    inst_cls: np.ndarray
    inst_err: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.int64))
    pairs: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.int64))
    has_inst: bool = False


def part_counts(
    y: np.ndarray,
    prob: np.ndarray,
    inst: np.ndarray | None = None,
    pred_inst: np.ndarray | None = None,
    pred_inst_cls: np.ndarray | None = None,
    pair_same: np.ndarray | None = None,
    pair_prob: np.ndarray | None = None,
) -> PartCounts:
    """Count everything needed for the metrics of one part.

    Parameters
    ----------
    y : ndarray of int, shape (n_faces,)
        True class per face.
    prob : ndarray of float, shape (n_faces, n_classes)
        Predicted class probabilities (softmax).
    inst : ndarray of int, shape (n_faces,), optional
        True instance id per face, -1 for stock. Without it (or without a
        prediction) no instance counts are made.
    pred_inst : ndarray of int, shape (n_faces,), optional
        Predicted instance id per face, -1 for stock (``group_instances``).
    pred_inst_cls : ndarray of int, shape (n_pred_instances,), optional
        Predicted class of every predicted instance.
    pair_same : ndarray of bool, shape (n_pairs,), optional
        Truth "same instance" for the feature/feature face pairs.
    pair_prob : ndarray of float, shape (n_pairs,), optional
        Predicted probability "same instance" for the same pairs.

    Returns
    -------
    PartCounts
    """
    n_cls = prob.shape[1]
    pred = prob.argmax(1)
    conf = np.zeros((n_cls, n_cls), dtype=np.int64)
    np.add.at(conf, (y, pred), 1)

    confidence = prob.max(1)
    bins = np.minimum((confidence * ECE_BINS).astype(int), ECE_BINS - 1)
    calib = np.zeros((ECE_BINS, 3))
    np.add.at(calib[:, 0], bins, 1)
    np.add.at(calib[:, 1], bins, confidence)
    np.add.at(calib[:, 2], bins, (pred == y).astype(float))

    inst_cls = np.zeros((n_cls, 7))
    out = PartCounts(conf=conf, calib=calib, inst_cls=inst_cls)
    if inst is None or pred_inst is None or pred_inst_cls is None:
        return out
    out.has_inst = True

    true_sets = {
        k: set(np.nonzero(inst == k)[0].tolist()) for k in np.unique(inst[inst >= 0])
    }
    true_cls = {k: int(y[min(s)]) for k, s in true_sets.items()}
    pred_sets = {k: set(np.nonzero(pred_inst == k)[0].tolist()) for k in range(len(pred_inst_cls))}
    for k in pred_sets:
        inst_cls[pred_inst_cls[k], 0] += 1
    for k in true_sets:
        inst_cls[true_cls[k], 1] += 1
    exact = {frozenset(s): true_cls[k] for k, s in true_sets.items()}
    for k, s in pred_sets.items():
        if exact.get(frozenset(s), -1) == pred_inst_cls[k]:
            inst_cls[pred_inst_cls[k], 2] += 1

    # Panoptic matching: IoU > 0.5 makes every match unique.
    matched_pred, matched_true = set(), set()
    for kt, st in true_sets.items():
        for kp, sp in pred_sets.items():
            if kp in matched_pred or pred_inst_cls[kp] != true_cls[kt]:
                continue
            iou = len(st & sp) / len(st | sp)
            if iou > PQ_IOU:
                inst_cls[true_cls[kt], 3] += 1
                inst_cls[true_cls[kt], 4] += iou
                matched_pred.add(kp)
                matched_true.add(kt)
                break
    for kp in pred_sets.keys() - matched_pred:
        inst_cls[pred_inst_cls[kp], 5] += 1
    for kt in true_sets.keys() - matched_true:
        inst_cls[true_cls[kt], 6] += 1

    both = (inst >= 0) & (pred_inst >= 0)
    merged = sum(len(set(inst[both & (pred_inst == k)])) > 1 for k in set(pred_inst[both]))
    split = sum(len(set(pred_inst[both & (inst == k)])) > 1 for k in set(inst[both]))
    out.inst_err = np.array([merged, split], dtype=np.int64)

    if pair_same is not None and pair_prob is not None:
        p = pair_prob > 0.5
        out.pairs = np.array(
            [(p & pair_same).sum(), (p & ~pair_same).sum(), (~p & pair_same).sum()],
            dtype=np.int64,
        )
    return out


@dataclass
class CountTable:
    """Per-part counts stacked into arrays (first axis = part), for fast sums."""

    conf: np.ndarray
    calib: np.ndarray
    inst_cls: np.ndarray
    inst_err: np.ndarray
    pairs: np.ndarray
    part_ok: np.ndarray
    part_inst_ok: np.ndarray
    has_inst: bool

    @classmethod
    def stack(cls, parts: Sequence[PartCounts]) -> CountTable:
        """Stack the counts of several parts."""
        conf = np.stack([p.conf for p in parts])
        inst_cls = np.stack([p.inst_cls for p in parts])
        n_pred, n_true, n_ok = inst_cls[:, :, 0].sum(1), inst_cls[:, :, 1].sum(1), inst_cls[:, :, 2].sum(1)
        return cls(
            conf=conf,
            calib=np.stack([p.calib for p in parts]),
            inst_cls=inst_cls,
            inst_err=np.stack([p.inst_err for p in parts]),
            pairs=np.stack([p.pairs for p in parts]),
            part_ok=(np.trace(conf, axis1=1, axis2=2) == conf.sum((1, 2))).astype(float),
            part_inst_ok=((n_ok == n_pred) & (n_ok == n_true)).astype(float),
            has_inst=all(p.has_inst for p in parts),
        )

    def __len__(self) -> int:
        return len(self.conf)

    def subset(self, mask: np.ndarray) -> CountTable:
        """Counts of the parts selected by a boolean mask."""
        return CountTable(
            self.conf[mask], self.calib[mask], self.inst_cls[mask], self.inst_err[mask],
            self.pairs[mask], self.part_ok[mask], self.part_inst_ok[mask], self.has_inst,
        )

    def weighted(self, w: np.ndarray) -> dict[str, np.ndarray]:
        """Sums over parts, part ``i`` counted ``w[i]`` times (bootstrap)."""
        return dict(
            conf=np.tensordot(w, self.conf, 1),
            calib=np.tensordot(w, self.calib, 1),
            inst_cls=np.tensordot(w, self.inst_cls, 1),
            inst_err=w @ self.inst_err,
            pairs=w @ self.pairs,
            part_ok=w @ self.part_ok,
            part_inst_ok=w @ self.part_inst_ok,
            n_parts=w.sum(),
        )


def _div(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray:
    """Element-wise a / b, NaN where b == 0."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)


def per_class(sums: dict[str, np.ndarray], has_inst: bool) -> dict[str, np.ndarray]:
    """Per-class metrics from summed counts (arrays of length n_classes, NaN if undefined)."""
    conf = sums["conf"]
    tp = np.diag(conf).astype(float)
    n_true, n_pred = conf.sum(1), conf.sum(0)
    out = dict(
        n_faces=n_true.astype(float),
        precision=_div(tp, n_pred),
        recall=_div(tp, n_true),
        iou=_div(tp, n_true + n_pred - tp),
        f1=_div(2 * tp, n_true + n_pred),
    )
    if has_inst:
        ic = sums["inst_cls"]
        n_p, n_t, n_ok, pq_tp, pq_iou, pq_fp, pq_fn = ic.T
        out.update(
            n_instances=n_t,
            inst_f1=_div(2 * n_ok, n_p + n_t),
            sq=_div(pq_iou, pq_tp),
            rq=_div(pq_tp, pq_tp + 0.5 * pq_fp + 0.5 * pq_fn),
            pq=_div(pq_iou, pq_tp + 0.5 * pq_fp + 0.5 * pq_fn),
        )
        out["inst_f1"][0] = out["sq"][0] = out["rq"][0] = out["pq"][0] = np.nan  # stock: no instances
    return out


def metrics_from_counts(sums: dict[str, np.ndarray], has_inst: bool) -> dict[str, float]:
    """Scalar metrics from summed counts (see the module docstring)."""
    conf = sums["conf"]
    cls = per_class(sums, has_inst)
    calib = sums["calib"]
    n = calib[:, 0].sum()
    ece = float(np.abs(calib[:, 1] - calib[:, 2]).sum() / n) if n else np.nan
    out = dict(
        n_parts=float(sums["n_parts"]),
        face_acc=float(np.trace(conf) / conf.sum()),
        miou=float(np.nanmean(cls["iou"])),
        macro_f1=float(np.nanmean(cls["f1"])),
        part_acc=float(sums["part_ok"] / sums["n_parts"]),
        ece=ece,
    )
    if has_inst:
        ic = sums["inst_cls"].sum(0)
        n_p, n_t, n_ok = ic[0], ic[1], ic[2]
        p, r = float(_div(n_ok, n_p)), float(_div(n_ok, n_t))
        feat = cls["pq"][1:]
        tp, fp, fn = sums["pairs"]
        present = ~np.isnan(feat)
        out.update(
            inst_precision=p,
            inst_recall=r,
            inst_f1=float(_div(2 * n_ok, n_p + n_t)),
            pq=float(np.nanmean(feat)) if present.any() else np.nan,
            sq=float(np.nanmean(cls["sq"][1:])) if present.any() else np.nan,
            rq=float(np.nanmean(cls["rq"][1:])) if present.any() else np.nan,
            merged=float(sums["inst_err"][0]),
            split=float(sums["inst_err"][1]),
            part_inst_acc=float(sums["part_inst_ok"] / sums["n_parts"]),
            pair_f1=float(_div(2 * tp, 2 * tp + fp + fn)),
        )
    return out


def compute(table: CountTable) -> dict[str, float]:
    """Scalar metrics of all parts in ``table``."""
    return metrics_from_counts(table.weighted(np.ones(len(table))), table.has_inst)


def bootstrap(
    table: CountTable, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap confidence intervals over parts.

    The parts are resampled with replacement ``n_boot`` times; the interval of
    every metric is the ``alpha/2`` and ``1 - alpha/2`` quantile of its
    resampled values. It reflects the uncertainty from the finite test set,
    not from the training (use several seeds for that).

    Returns
    -------
    dict
        Metric name -> (lower, upper).
    """
    rng = np.random.default_rng(seed)
    n = len(table)
    samples: dict[str, list[float]] = {}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for k, v in metrics_from_counts(table.weighted(w), table.has_inst).items():
            samples.setdefault(k, []).append(v)
    return {
        k: (float(np.nanquantile(v, alpha / 2)), float(np.nanquantile(v, 1 - alpha / 2)))
        for k, v in samples.items()
    }
