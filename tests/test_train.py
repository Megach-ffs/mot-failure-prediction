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


# ---------------------------------------------------------------- the model zoo
def _xy(n=400, seed=0):
    from test_pipeline import _clean_frame

    from motfail import features as f

    return f.feature_frame(f.add_features(_clean_frame(n, seed)))


@pytest.mark.parametrize("name", ["dummy", "logreg", "knn", "gnb", "tree", "forest", "xgb"])
def test_every_model_fits_behind_the_preprocessor(name):
    from motfail.train import make_pipeline

    X, y = _xy()
    pipe = make_pipeline(name)
    if name == "forest":
        pipe.set_params(clf__n_estimators=20)
    if name == "xgb":
        pipe.set_params(clf__n_estimators=20)
    p = pipe.fit(X, y).predict_proba(X)[:, 1]
    assert p.shape == (len(X),)
    assert ((p >= 0) & (p <= 1)).all()


def test_tune_returns_prefixed_params_and_refits_on_pr_auc():
    from motfail.train import tune

    X, y = _xy()
    search = tune("logreg", X, y, n_iter=2)
    assert search.best_params_ and all(k.startswith("clf__") for k in search.best_params_)
    assert search.refit == "pr_auc"
    assert {"mean_test_pr_auc", "mean_test_roc_auc"} <= set(search.cv_results_)


def test_a_small_list_space_is_searched_exhaustively():
    from motfail.train import tune

    X, y = _xy()
    search = tune("knn", X, y, n_iter=50)  # the knn space has 5 × 2 = 10 combinations
    assert len(search.cv_results_["params"]) == 10


def test_undersampling_changes_only_the_training_rows():
    from imblearn.under_sampling import RandomUnderSampler

    from motfail.train import make_pipeline

    X, y = _xy(600)
    pipe = make_pipeline("logreg", sampler=RandomUnderSampler(random_state=0))
    pipe.fit(X.iloc[:400], y.iloc[:400])
    assert pipe.predict_proba(X.iloc[400:]).shape == (200, 2)  # every scored row kept


def test_save_model_round_trip_and_size_limit(tmp_path, monkeypatch):
    from motfail import train

    X, y = _xy()
    pipe = train.make_pipeline("logreg").fit(X, y)
    size = train.save_model(pipe, tmp_path / "m.joblib")
    assert 0 < size < 1
    loaded = train.load_model(tmp_path / "m.joblib")
    assert np.allclose(loaded.predict_proba(X), pipe.predict_proba(X))
    monkeypatch.setattr(train, "MAX_MODEL_MB", 1e-6)
    with pytest.raises(ValueError, match="limit"):
        train.save_model(pipe, tmp_path / "big.joblib")
    assert not (tmp_path / "big.joblib").exists()


def test_top_results_lists_the_best_first():
    from motfail.train import top_results, tune

    X, y = _xy()
    table = top_results(tune("knn", X, y), n=3)
    assert len(table) == 3
    assert {"n_neighbors", "weights", "PR-AUC", "± sd", "train PR-AUC"} <= set(table.columns)
    assert table["PR-AUC"].is_monotonic_decreasing
