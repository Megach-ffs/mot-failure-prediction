"""The group-rate baseline: a hierarchical lookup table of fail rates."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from motfail.train import GroupRateClassifier


def _frame():
    # ages 4 and 5 fall in band "3–5"; age 10 in "9–11"
    X = pd.DataFrame({
        "vehicle_age": [4.0, 4.5, 5.0, 5.5, 10.0, 10.5, 10.2, 10.8],
        "make_model": ["A | x", "A | x", "A | x", "B | y", "A | x", "B | y", "B | y", "B | y"],
    })  # fmt: skip
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    return X, y


def test_m_estimate_by_hand():
    # overall rate 3/8 = 0.375.
    # band "3–5": 2 fails in 4 → (2 + 2·0.375) / (4 + 2) = 2.75 / 6
    # cell ("3–5", "A | x"): 2 fails in 3 → (2 + 2·band) / (3 + 2)
    X, y = _frame()
    model = GroupRateClassifier(keys=("age_band", "make_model"), m=2.0).fit(X, y)
    band = 2.75 / 6
    cell = (2 + 2 * band) / 5
    assert model.prior_ == pytest.approx(0.375)
    assert model.predict_proba(X.iloc[[0]])[0, 1] == pytest.approx(cell)


def test_unseen_model_gets_its_age_band_rate():
    X, y = _frame()
    model = GroupRateClassifier(keys=("age_band", "make_model"), m=2.0).fit(X, y)
    new = pd.DataFrame({"vehicle_age": [4.2], "make_model": ["Z | never seen"]})
    assert model.predict_proba(new)[0, 1] == pytest.approx(2.75 / 6)


def test_unseen_band_and_missing_values_get_the_overall_rate():
    X, y = _frame()
    model = GroupRateClassifier(keys=("age_band", "make_model"), m=2.0).fit(X, y)
    new = pd.DataFrame({"vehicle_age": [30.0, np.nan], "make_model": ["A | x", None]})
    assert model.predict_proba(new)[:, 1] == pytest.approx([0.375, 0.375])


def test_m_zero_gives_raw_rates_and_large_m_gives_the_parent_rate():
    X, y = _frame()
    raw = GroupRateClassifier(keys=("age_band", "make_model"), m=0.0).fit(X, y)
    assert raw.predict_proba(X.iloc[[0]])[0, 1] == pytest.approx(2 / 3)
    flat = GroupRateClassifier(keys=("age_band", "make_model"), m=1e9).fit(X, y)
    assert flat.predict_proba(X.iloc[[0]])[0, 1] == pytest.approx(0.375)


def test_proba_shape_and_rows_sum_to_one():
    X, y = _frame()
    p = GroupRateClassifier().fit(X, y).predict_proba(X)
    assert p.shape == (len(X), 2)
    assert np.allclose(p.sum(axis=1), 1)
    assert set(GroupRateClassifier().fit(X, y).predict(X)) <= {0, 1}


def test_extra_keys_and_sklearn_cross_validation():
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({
        "vehicle_age": rng.uniform(3, 20, n),
        "make_model": rng.choice(["A | x", "B | y", "C | z"], n),
        "prev_result": rng.choice(["P", "F", "none"], n),
    })  # fmt: skip
    y = ((X["prev_result"] == "F") | (rng.random(n) < 0.2)).astype(int).to_numpy()
    model = GroupRateClassifier(keys=("age_band", "prev_result", "make_model"))
    assert clone(model).get_params()["keys"] == ("age_band", "prev_result", "make_model")
    scores = cross_val_score(model, X, y, cv=3, scoring="roc_auc")
    assert scores.mean() > 0.7  # it learns the prev_result signal
