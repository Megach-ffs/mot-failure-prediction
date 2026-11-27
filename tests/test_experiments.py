"""The on-disk cache for section D experiments."""

import numpy as np
import pandas as pd
from scipy.stats import loguniform

from motfail import experiments as ex


def test_cache_computes_once_then_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "CACHE_DIR", tmp_path)
    calls = []

    def compute():
        calls.append(1)
        return {"answer": 42}

    assert ex.cached("step", "key-1", compute) == {"answer": 42}
    assert ex.cached("step", "key-1", compute) == {"answer": 42}
    assert len(calls) == 1


def test_a_changed_key_recomputes(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "CACHE_DIR", tmp_path)
    ex.cached("step", "old", lambda: 1)
    assert ex.cached("step", "new", lambda: 2) == 2
    assert ex.cached("step", "new", lambda: 3) == 2  # the new value is now cached


def test_rerun_flag_forces_a_recompute(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "CACHE_DIR", tmp_path)
    ex.cached("step", "k", lambda: 1)
    monkeypatch.setattr(ex, "RERUN", True)
    assert ex.cached("step", "k", lambda: 2) == 2


def test_describe_is_stable_for_scipy_distributions():
    space = {"clf__C": loguniform(1e-3, 1e2), "clf__weights": ["uniform", "distance"]}
    again = {"clf__weights": ["uniform", "distance"], "clf__C": loguniform(1e-3, 1e2)}
    assert ex.describe(space) == ex.describe(again)
    assert "0x" not in ex.describe(space)  # no memory addresses
    assert ex.describe({"clf__C": loguniform(1e-3, 1e1)}) != ex.describe({"clf__C": loguniform(1e-3, 1e2)})


def test_data_hash_changes_with_rows_or_labels():
    X = pd.DataFrame({"a": range(5)}, index=[10, 11, 12, 13, 14])
    y = np.array([0, 1, 0, 1, 0])
    base = ex.data_hash(X, y)
    assert ex.data_hash(X, y) == base
    assert ex.data_hash(X.iloc[:4], y[:4]) != base
    assert ex.data_hash(X, 1 - y) != base


def test_run_search_is_cached(tmp_path, monkeypatch):
    from test_train import _xy

    monkeypatch.setattr(ex, "CACHE_DIR", tmp_path)
    X, y = _xy()
    first = ex.run_search("logreg", X, y, n_iter=2)
    second = ex.run_search("logreg", X, y, n_iter=2)
    assert first.best_params_ == second.best_params_
    assert list(tmp_path.glob("search_logreg*.joblib"))
    assert all(k.startswith("clf__") for k in first.best_params_)
