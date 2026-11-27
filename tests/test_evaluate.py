"""Evaluation metrics, checked against the hand-worked examples of lecture 9 (imbalanced classification)."""

import numpy as np
import pytest

from motfail.evaluate import (
    best_threshold,
    bootstrap_ci,
    bootstrap_diff,
    lift_table,
    ranking_metrics,
    threshold_metrics,
)


def confusion_data(tp, fp, fn, tn):
    """Labels and 0/1 scores that give exactly this confusion matrix at threshold 0.5."""
    y = np.array([1] * tp + [0] * fp + [1] * fn + [0] * tn)
    p = np.array([1.0] * tp + [1.0] * fp + [0.0] * fn + [0.0] * tn)
    return y, p


def test_threshold_metrics_match_the_worked_example():
    # TP=60, FP=90, FN=40, TN=810: sensitivity 0.6, specificity 0.9, precision 0.4
    m = threshold_metrics(*confusion_data(60, 90, 40, 810), threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (60, 90, 40, 810)
    assert m["tpr"] == pytest.approx(0.6)
    assert m["recall"] == m["tpr"]
    assert m["tnr"] == pytest.approx(0.9)
    assert m["precision"] == pytest.approx(0.4)
    assert m["accuracy"] == pytest.approx(0.87)
    assert m["g_mean"] == pytest.approx(0.735, abs=1e-3)
    assert m["f1"] == pytest.approx(0.48)
    assert m["f2"] == pytest.approx(0.545, abs=1e-3)


def test_threshold_is_inclusive_like_precision_recall_curve():
    m = threshold_metrics(np.array([1, 0]), np.array([0.5, 0.2]), threshold=0.5)
    assert m["tp"] == 1


def test_no_positive_predictions_gives_zero_not_an_error():
    m = threshold_metrics(np.array([1, 0, 0]), np.array([0.1, 0.2, 0.3]), threshold=0.9)
    assert m["precision"] == 0 and m["f2"] == 0 and m["g_mean"] == 0


def test_brier_and_skill_match_the_worked_example():
    y, p = np.array([1, 0, 0, 1]), np.array([0.9, 0.2, 0.6, 0.4])
    m = ranking_metrics(y, p, reference=0.5)
    assert m["brier"] == pytest.approx(0.1925)
    assert m["brier_skill"] == pytest.approx(0.23)


def test_predicting_the_prevalence_has_zero_skill():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.28).astype(int)
    m = ranking_metrics(y, np.full(1000, y.mean()) + rng.normal(0, 1e-9, 1000))
    assert m["brier_skill"] == pytest.approx(0, abs=1e-6)
    assert m["roc_auc"] == pytest.approx(0.5, abs=0.1)


def test_best_threshold_finds_the_perfect_cut_on_separable_data():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    t = best_threshold(y, p, beta=2)
    assert 0.3 < t <= 0.7
    assert threshold_metrics(y, p, t)["f2"] == 1


def test_best_threshold_gives_the_maximum_f_beta():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.3).astype(int)
    p = np.clip(0.3 + 0.25 * (y - 0.3) + rng.normal(0, 0.2, 2000), 0, 1)
    t = best_threshold(y, p, beta=2)
    best = threshold_metrics(y, p, t)["f2"]
    for other in np.linspace(0.01, 0.99, 50):
        assert threshold_metrics(y, p, other)["f2"] <= best + 1e-12


def test_bootstrap_of_a_model_against_itself_is_zero():
    rng = np.random.default_rng(2)
    y = (rng.random(500) < 0.3).astype(int)
    p = rng.random(500)
    assert bootstrap_diff(y, p, p, "pr_auc", n_boot=50) == (0.0, 0.0, 0.0)


def test_bootstrap_detects_a_clearly_better_model():
    rng = np.random.default_rng(3)
    y = (rng.random(3000) < 0.3).astype(int)
    good = np.clip(0.3 + 0.4 * (y - 0.3) + rng.normal(0, 0.15, 3000), 0, 1)
    noise = rng.random(3000)
    mean, lo, hi = bootstrap_diff(y, good, noise, "roc_auc", n_boot=200)
    assert lo > 0 and lo <= mean <= hi


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(4)
    y = (rng.random(3000) < 0.3).astype(int)
    p = np.clip(0.3 + 0.3 * (y - 0.3) + rng.normal(0, 0.2, 3000), 0, 1)
    point, lo, hi = bootstrap_ci(y, p, "pr_auc", n_boot=200)
    assert lo < point < hi
    assert hi - lo < 0.1


def test_bootstrap_rejects_an_unknown_metric():
    with pytest.raises(ValueError, match="metric"):
        bootstrap_ci(np.array([0, 1]), np.array([0.2, 0.8]), "accuracy")


def test_lift_table_ranks_the_riskiest_decile_first():
    rng = np.random.default_rng(5)
    y = (rng.random(5000) < 0.3).astype(int)
    p = np.clip(0.3 + 0.4 * (y - 0.3) + rng.normal(0, 0.2, 5000), 0, 1)
    t = lift_table(y, p)
    assert list(t.columns) == ["decile", "tests", "mean_p", "fail_rate", "lift", "cum_share_of_fails"]
    assert len(t) == 10 and t["tests"].sum() == 5000
    assert t["fail_rate"].iloc[0] == t["fail_rate"].max()
    assert t["lift"].iloc[0] > 1
    assert t["cum_share_of_fails"].iloc[-1] == pytest.approx(1.0)
    assert t["cum_share_of_fails"].is_monotonic_increasing


def test_lift_table_splits_tied_scores_into_equal_deciles():
    t = lift_table(np.array([0, 1] * 50), np.full(100, 0.3))
    assert (t["tests"] == 10).all()


@pytest.mark.parametrize("metric", ["roc_auc", "pr_auc", "brier"])
def test_fast_weighted_metrics_match_sklearn_with_ties(metric):
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    from motfail.evaluate import _Sorted

    sk = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score, "brier": brier_score_loss}[metric]
    rng = np.random.default_rng(6)
    y = (rng.random(400) < 0.3).astype(int)
    p = np.round(rng.random(400), 1)  # only 11 distinct scores: many ties
    w = rng.integers(0, 4, 400).astype(float)
    assert getattr(_Sorted(y, p), metric)(w) == pytest.approx(sk(y, p, sample_weight=w), rel=1e-12)


def test_bootstrap_ci_equals_resampling_rows():
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(7)
    y = (rng.random(300) < 0.3).astype(int)
    p = rng.random(300)
    # the same draws as _boot_weights, but as explicit resampled rows
    draws = np.random.default_rng(42)
    stats = []
    for _ in range(20):
        i = draws.integers(0, 300, 300)
        stats.append(average_precision_score(y[i], p[i]))
    _, lo, hi = bootstrap_ci(y, p, "pr_auc", n_boot=20, seed=42)
    assert (lo, hi) == pytest.approx(tuple(np.percentile(stats, [2.5, 97.5])), rel=1e-12)


def test_cost_threshold():
    from motfail.evaluate import cost_threshold

    assert cost_threshold(3) == pytest.approx(0.25)
    assert cost_threshold(1) == pytest.approx(0.5)
    assert cost_threshold(5) == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        cost_threshold(0)


def test_cost_threshold_minimises_expected_cost_when_calibrated():
    from motfail.evaluate import cost_threshold

    # calibrated scores: a car with score p fails with probability p
    rng = np.random.default_rng(8)
    p = rng.random(200_000)
    y = (rng.random(200_000) < p).astype(int)
    c = 3.0

    def cost(t):
        m = threshold_metrics(y, p, t)
        return c * m["fn"] + m["fp"]

    t_star = cost_threshold(c)
    assert all(cost(t_star) <= cost(t) for t in (0.1, 0.15, 0.2, 0.3, 0.35, 0.5))


def test_calibration_error_is_small_for_calibrated_scores_and_large_otherwise():
    from motfail.evaluate import calibration_error

    rng = np.random.default_rng(9)
    p = rng.random(100_000)
    y = (rng.random(100_000) < p).astype(int)
    ece, worst = calibration_error(y, p)
    assert ece < 0.01 and worst < 0.02
    ece_bad, _ = calibration_error(y, np.clip(p + 0.2, 0, 1))  # every score 0.2 too high (until clipped)
    assert ece_bad > 0.1


def test_calibration_error_by_hand():
    from motfail.evaluate import calibration_error

    # two bins: scores 0.1 (observed 0/2 fail) and 0.9 (observed 1/2 fail)
    ece, worst = calibration_error([0, 0, 1, 0], [0.1, 0.1, 0.9, 0.9], n_bins=2)
    assert ece == pytest.approx((0.1 + 0.4) / 2)
    assert worst == pytest.approx(0.4)


def test_grouped_permutation_importance_finds_the_signal_and_ignores_noise():
    import pandas as pd

    from motfail.evaluate import grouped_permutation_importance

    rng = np.random.default_rng(10)
    n = 5000
    signal = rng.normal(size=n)
    X = pd.DataFrame({"a": signal, "a_copy": signal + rng.normal(0, 0.01, n), "noise": rng.normal(size=n)})
    y = (signal + rng.normal(0, 0.5, n) > 0.5).astype(int)

    def predict(frame):
        return 1 / (1 + np.exp(-(frame["a"] + frame["a_copy"]) / 2))

    imp = grouped_permutation_importance(
        predict, X, y, {"a": ["a"], "noise": ["noise"], "a and its copy": ["a", "a_copy"]}, n_repeats=3)
    drop = imp.set_index("feature")["PR-AUC drop"]
    assert drop["noise"] == pytest.approx(0, abs=1e-12)
    assert drop["a and its copy"] > drop["a"] > 0  # the copy hides part of a's importance
    assert list(X.columns) == ["a", "a_copy", "noise"]  # the input is not modified


def test_group_metrics_by_hand():
    from motfail.evaluate import group_metrics

    y = [1, 0, 1, 0, 1, 1]
    p = [0.9, 0.6, 0.2, 0.1, 0.8, 0.7]
    g = ["A", "A", "A", "A", "B", "B"]
    t = group_metrics(y, p, g, threshold=0.5)
    assert t.loc["A", "tests"] == 4 and t.loc["A", "recall"] == pytest.approx(0.5)
    assert t.loc["A", "false-positive rate"] == pytest.approx(0.5)
    assert t.loc["A", "calibration gap"] == pytest.approx(0.45 - 0.5)
    assert t.loc["B", "recall"] == 1.0
    assert list(group_metrics(y, p, g, 0.5, min_tests=3).index) == ["A"]
