"""Models: the group-rate baseline, run-size settings, and (section D) the model zoo.

`MOTFAIL_FAST=1` (set in CI) shrinks the hyper-parameter searches so the notebook
runs in a few minutes; the submitted notebook is run without it.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from motfail.features import age_band

FAST = os.environ.get("MOTFAIL_FAST") == "1"
SEARCH_ROWS = 50_000 if FAST else 200_000  # train rows used by each hyper-parameter search
N_ITER = 4 if FAST else 20  # random-search candidates per model
# Parallel CV workers. Each worker holds its own copy of the training data, so this is
# capped so the notebook fits a 10 GB laptop (one worker per core, 20 here, risks running out of memory).
N_JOBS = min(4, os.cpu_count() or 1)

MISSING = "(missing)"


class GroupRateClassifier(ClassifierMixin, BaseEstimator):
    """Predict a car's fail probability as the smoothed fail rate of its group.

    The groups are nested: with keys ("age_band", "make_model"), a car's rate is
    that of its make+model within its age band, shrunk towards the rate of its age
    band, which is shrunk towards the overall rate (m-estimate at every level):

        rate(group) = (fails + m · rate(parent)) / (tests + m)

    A group never seen in training gets its parent's rate, and a missing key value
    is a group of its own. `age_band` is derived from `vehicle_age`; any other key
    is a column of X. This is the "lookup table" a buyer could build without ML.
    """

    def __init__(self, keys: tuple[str, ...] = ("age_band", "make_model"), m: float = 50.0):
        self.keys = keys
        self.m = m

    def _key_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = {}
        for key in self.keys:
            col = age_band(X["vehicle_age"]) if key == "age_band" else X[key]
            cols[key] = col.astype("string").fillna(MISSING).to_numpy()
        return pd.DataFrame(cols)

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y).astype(float)
        self.classes_ = np.array([0, 1])
        self.prior_ = float(y.mean())
        keys = self._key_frame(X).assign(_y=y)
        parent = pd.Series(self.prior_, index=keys.index)
        self.tables_ = []
        for depth in range(1, len(self.keys) + 1):
            level = list(self.keys[:depth])
            stats = keys.assign(_parent=parent).groupby(level, sort=False).agg(
                fails=("_y", "sum"), tests=("_y", "size"), parent=("_parent", "first"))
            stats["rate"] = (stats["fails"] + self.m * stats["parent"]) / (stats["tests"] + self.m)
            table = stats["rate"].reset_index()
            self.tables_.append(table)
            parent = keys[level].merge(table, on=level, how="left")["rate"]
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        keys = self._key_frame(X)
        p = np.full(len(keys), self.prior_)
        for depth, table in enumerate(self.tables_, start=1):
            rate = keys[list(self.keys[:depth])].merge(table, on=list(self.keys[:depth]), how="left")["rate"]
            found = rate.notna().to_numpy()
            p[found] = rate.to_numpy()[found]  # unseen at this level: keep the parent's rate
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
