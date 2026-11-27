"""Evaluation metrics for the fail/pass classifier.

Conventions used everywhere (notebook sections D and E, and the app):
- A test is predicted to fail when its probability is **at or above** the threshold
  (p >= t), the same rule as sklearn's `precision_recall_curve`.
- PR-AUC is **average precision** (sklearn `average_precision_score`): the step-wise
  area under the precision-recall curve. The trapezoid rule over-estimates it on a
  PR curve, so it is not used.
- The operating threshold comes from costs, not from maximising a score (D13):
  with calibrated probabilities, predicting "fail" is the cheaper decision when
  p >= 1 / (1 + c), where c = cost of a missed fail / cost of a false alarm
  (`cost_threshold`). F-beta-max thresholds (`best_threshold`) are kept for
  comparison. Thresholds are set on validation data; the test set is scored once (E.1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

RANKING_METRICS = {
    "roc_auc": roc_auc_score,
    "pr_auc": average_precision_score,
    "brier": brier_score_loss,
}


def _div(a: float, b: float) -> float:
    """a / b, or 0 when b is 0 (e.g. precision when nothing is predicted positive)."""
    return float(a / b) if b else 0.0


def f_beta(precision: float, recall: float, beta: float) -> float:
    """F-beta = (1 + b²)·P·R / (b²·P + R). beta = 2 weights recall more (lecture 9)."""
    b2 = beta**2
    return _div((1 + b2) * precision * recall, b2 * precision + recall)


def threshold_metrics(y, p, threshold: float) -> dict[str, float]:
    """Confusion-matrix metrics for the rule "fail if p >= threshold".

    Keys: tp, fp, fn, tn, tpr (= recall, sensitivity), tnr (specificity), precision,
    recall, accuracy, f1, f2, g_mean = sqrt(tpr * tnr), mcc (Matthews correlation,
    beyond the slides).
    """
    y = np.asarray(y).astype(bool)
    pred = np.asarray(p) >= threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    tpr, tnr, precision = _div(tp, tp + fn), _div(tn, tn + fp), _div(tp, tp + fp)
    mcc_den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "tpr": tpr, "tnr": tnr, "precision": precision, "recall": tpr,
        "accuracy": _div(tp + tn, tp + fp + fn + tn),
        "f1": f_beta(precision, tpr, 1.0),
        "f2": f_beta(precision, tpr, 2.0),
        "g_mean": float(np.sqrt(tpr * tnr)),
        "mcc": _div(tp * tn - fp * fn, mcc_den),
    }  # fmt: skip


def ranking_metrics(y, p, reference: float | None = None) -> dict[str, float]:
    """Threshold-free metrics: roc_auc, pr_auc (average precision), brier, brier_skill, log_loss.

    brier_skill = 1 - Brier / Brier_ref, where the reference model always predicts
    `reference` (default: the fail rate of `y`, so 0 means "no better than knowing
    the base rate").
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    ref = float(y.mean()) if reference is None else reference
    brier = brier_score_loss(y, p)
    brier_ref = float(np.mean((ref - y) ** 2))
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier),
        "brier_skill": 1 - _div(brier, brier_ref),
        "log_loss": float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15))),
    }


def calibration_error(y, p, n_bins: int = 10) -> tuple[float, float]:
    """Expected calibration error and the worst bin gap, with equal-frequency bins.

    Cars are sorted by predicted probability and cut into n_bins equal groups; in each,
    the gap is |observed fail rate - mean prediction|. ECE is the size-weighted mean gap.
    """
    df = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    g = df.groupby("bin").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    gaps = (g["y"] - g["p"]).abs()
    return float((gaps * g["n"]).sum() / g["n"].sum()), float(gaps.max())


def cost_threshold(cost_ratio: float) -> float:
    """Threshold that minimises expected cost for calibrated probabilities.

    Flag a car when the expected cost of passing it, p · c, exceeds that of
    flagging it, (1 - p) · 1, i.e. when p >= 1 / (1 + c). c = 3 gives 0.25.
    """
    if cost_ratio <= 0:
        raise ValueError("cost_ratio must be positive")
    return 1.0 / (1.0 + cost_ratio)


def best_threshold(y_val, p_val, beta: float = 2.0) -> float:
    """The threshold that maximises F-beta on validation data.

    Every distinct predicted probability is a candidate (sklearn's
    precision_recall_curve), so the search is exact, not a grid.
    """
    precision, recall, thresholds = precision_recall_curve(y_val, p_val)
    # the last precision/recall pair (1, 0) has no threshold
    scores = [f_beta(pr, rc, beta) for pr, rc in zip(precision[:-1], recall[:-1], strict=True)]
    return float(thresholds[int(np.argmax(scores))])


class _Sorted:
    """Labels and scores sorted once by descending score, for fast weighted metrics.

    A bootstrap resample equals giving each row a count weight (how often it was
    drawn), so the metrics below take weights and never re-sort: each resample costs
    O(n) instead of O(n log n). Weights are given in the original row order. They match sklearn's metrics with `sample_weight`
    (tested), including tied scores, which share one threshold.
    """

    def __init__(self, y, p):
        self.order = np.argsort(-np.asarray(p, dtype=float), kind="mergesort")
        self.y = np.asarray(y, dtype=float)[self.order]
        self.p = np.asarray(p, dtype=float)[self.order]
        # last index of each run of equal scores = one candidate threshold
        self.ends = np.r_[np.flatnonzero(np.diff(self.p)), len(self.p) - 1]

    def _counts(self, w):
        w = w[self.order]  # weights arrive in the original row order
        tps = np.cumsum(w * self.y)[self.ends]
        fps = np.cumsum(w * (1 - self.y))[self.ends]
        return tps, fps

    def roc_auc(self, w):
        tps, fps = self._counts(w)
        tpr, fpr = np.r_[0, tps] / tps[-1], np.r_[0, fps] / fps[-1]
        return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))

    def pr_auc(self, w):
        tps, fps = self._counts(w)
        precision = tps / np.maximum(tps + fps, 1e-300)
        recall = np.r_[0, tps / tps[-1]]
        return float(np.sum(np.diff(recall) * precision))

    def brier(self, w):
        return float(np.sum(w[self.order] * (self.p - self.y) ** 2) / np.sum(w))


def _check_metric(name: str) -> None:
    if name not in RANKING_METRICS:
        raise ValueError(f"unknown metric {name!r}; use one of {sorted(RANKING_METRICS)}")


def _boot_weights(n: int, n_boot: int, seed: int):
    """Row counts of n_boot bootstrap resamples (each a multinomial draw of n rows)."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, n, n), minlength=n).astype(float)


def bootstrap_ci(y, p, metric: str, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Point estimate and 95% percentile bootstrap interval of one ranking metric."""
    _check_metric(metric)
    s = _Sorted(y, p)
    fn = getattr(s, metric)
    stats = [fn(w) for w in _boot_weights(len(s.y), n_boot, seed)]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(RANKING_METRICS[metric](y, p)), float(lo), float(hi)


def bootstrap_diff(y, p_a, p_b, metric: str, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Mean of metric(a) - metric(b) and its 95% percentile interval, by **paired** bootstrap.

    Both models are scored on the same resampled rows, so the interval is for the
    difference itself. If it excludes 0, model a is better (or worse) beyond
    sampling noise in this data set.
    """
    _check_metric(metric)
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    fa, fb = getattr(_Sorted(y, p_a), metric), getattr(_Sorted(y, p_b), metric)
    diffs = [fa(w) - fb(w) for w in _boot_weights(len(y), n_boot, seed)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def lift_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Tests ranked by predicted risk and cut into equal bins (decile 1 = riskiest).

    lift = the bin's fail rate / the overall fail rate. cum_share_of_fails = the share
    of all fails caught by inspecting this bin and every riskier one.
    Ties are broken by row order, so the bins are always equal in size.
    """
    df = pd.DataFrame({"y": np.asarray(y).astype(int), "p": np.asarray(p, dtype=float)})
    rank = df["p"].rank(method="first", ascending=False)
    df["decile"] = pd.qcut(rank, n_bins, labels=range(1, n_bins + 1)).astype(int)
    t = df.groupby("decile").agg(tests=("y", "size"), mean_p=("p", "mean"), fail_rate=("y", "mean")).reset_index()
    t["lift"] = t["fail_rate"] / df["y"].mean()
    t["cum_share_of_fails"] = (t["fail_rate"] * t["tests"]).cumsum() / df["y"].sum()
    return t


def grouped_permutation_importance(predict, X: pd.DataFrame, y, groups: dict[str, list[str]],
                                   n_repeats: int = 5, seed: int = 42) -> pd.DataFrame:
    """Drop in PR-AUC when the columns of each group are shuffled together (same row order).

    `predict` maps a feature frame to fail probabilities. Shuffling correlated columns
    together (e.g. all previous-test features) measures what the group adds as a
    whole; shuffled one at a time, correlated features hide each other's importance.
    """
    y = np.asarray(y)
    base = average_precision_score(y, predict(X))
    rng = np.random.default_rng(seed)
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            order = rng.permutation(len(X))
            for col in cols:
                Xp[col] = X[col].to_numpy()[order]
            drops.append(base - average_precision_score(y, predict(Xp)))
        rows.append({"feature": name, "columns": len(cols), "PR-AUC drop": float(np.mean(drops)),
                     "± sd": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("PR-AUC drop", ascending=False).reset_index(drop=True)


def group_metrics(y, p, groups, threshold: float, min_tests: int = 0) -> pd.DataFrame:
    """Per-group error rates at a threshold: tests, fail rate, mean prediction, calibration
    gap (mean prediction - fail rate), recall (TPR), false-positive rate and precision."""
    df = pd.DataFrame({"y": np.asarray(y).astype(int), "p": np.asarray(p, dtype=float),
                       "g": np.asarray(groups, dtype=object)})
    rows = []
    for g, d in df.groupby("g", sort=True):
        if len(d) < min_tests:
            continue
        m = threshold_metrics(d["y"], d["p"], threshold)
        rows.append({"group": g, "tests": len(d), "fail rate": d["y"].mean(), "mean p": d["p"].mean(),
                     "calibration gap": d["p"].mean() - d["y"].mean(), "recall": m["tpr"],
                     "false-positive rate": 1 - m["tnr"], "precision": m["precision"]})
    return pd.DataFrame(rows).set_index("group")
