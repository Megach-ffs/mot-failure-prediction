"""Models: the group-rate baseline, run-size settings, and (section D) the model zoo.

`MOTFAIL_FAST=1` (set in CI) shrinks the hyper-parameter searches so the notebook
runs in a few minutes; the submitted notebook is run without it.
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from motfail.features import age_band
from motfail.pipeline import SEED, make_preprocessor

FAST = os.environ.get("MOTFAIL_FAST") == "1"
SEARCH_ROWS = 50_000 if FAST else 200_000  # train rows used by each hyper-parameter search
N_ITER = 4 if FAST else 20  # random-search candidates per model
FIT_ALL_TRAIN = not FAST  # final refits use all 700k training rows (in CI: the search rows)
# Parallel CV workers. Each worker holds its own copy of the training data, so this is
# capped so the notebook fits a 10 GB laptop (one worker per core, 20 here, risks running out of memory).
N_JOBS = min(4, os.cpu_count() or 1)
# Threads for each forest/XGBoost fit inside a CV worker, so the 4 workers fill the cores.
# Measured (D12): a 5-fold forest CV ran 2.6x faster with 5 threads per fit than with 1.
THREADS_PER_FIT = max(1, (os.cpu_count() or 1) // N_JOBS)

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


# ---------------------------------------------------------------- the model zoo (section D)
# Each model sits behind the same preprocessor (motfail.pipeline). The searches run
# N_JOBS CV folds in parallel; forest and XGBoost also use THREADS_PER_FIT threads each.
MODELS = {
    "dummy": lambda: DummyClassifier(strategy="prior"),
    "logreg": lambda: LogisticRegression(max_iter=2000),
    "knn": lambda: KNeighborsClassifier(),
    "gnb": lambda: GaussianNB(),
    "tree": lambda: DecisionTreeClassifier(random_state=SEED),
    # 300 trees, not tuned: more trees only lower the variance (and cost time); they do not overfit
    "forest": lambda: RandomForestClassifier(
        n_estimators=300, oob_score=True, n_jobs=THREADS_PER_FIT, random_state=SEED),
    "xgb": lambda: XGBClassifier(tree_method="hist", eval_metric="aucpr", n_jobs=THREADS_PER_FIT, random_state=SEED),
}

# Search spaces (sampled by RandomizedSearchCV). Imbalance settings (class_weight,
# scale_pos_weight, resampling) are left out on purpose: D.7 compares them separately.
# Leaf sizes are fractions of the training rows, so a value tuned on a subsample
# means the same when the model is refitted on the full training set.
SEARCH_SPACES = {
    "logreg": {"clf__C": loguniform(1e-3, 1e2)},
    "knn": {"clf__n_neighbors": [5, 15, 25, 51, 101], "clf__weights": ["uniform", "distance"]},
    "gnb": {"clf__var_smoothing": loguniform(1e-11, 1e-5)},
    "tree": {
        "clf__max_depth": randint(4, 21),
        "clf__min_samples_leaf": loguniform(1e-4, 1e-2),  # 20 to 2,000 rows of 200k
        "clf__ccp_alpha": [0.0, 1e-5, 1e-4, 1e-3],
    },
    "forest": {
        "clf__max_features": ["sqrt", 0.3],
        "clf__min_samples_leaf": loguniform(1e-4, 2.5e-3),  # 20 to 500 rows of 200k
        "clf__max_depth": [10, 16, None],
    },
    "xgb": {
        "clf__learning_rate": loguniform(0.02, 0.3),
        "clf__max_depth": randint(3, 9),  # S7: 3 to 6 is typical; depth 10 overfitted in a timing run
        "clf__n_estimators": randint(200, 1001),
        "clf__subsample": uniform(0.6, 0.4),
        "clf__colsample_bytree": uniform(0.5, 0.5),
    },
}

SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc"}


def make_pipeline(name: str, sampler=None, **preprocessor_args):
    """Preprocessor + (optional resampler) + model. With a sampler it is an imblearn
    Pipeline, which resamples the training folds only and never the rows it scores."""
    steps = [("pre", make_preprocessor(seed=SEED, **preprocessor_args))]
    if sampler is not None:
        steps.append(("sample", sampler))
    steps.append(("clf", MODELS[name]()))
    return ImbPipeline(steps) if sampler is not None else Pipeline(steps)


def cv_folds() -> StratifiedKFold:
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def tune(name: str, X, y, sampler=None, n_iter: int = N_ITER) -> RandomizedSearchCV:
    """Random search over SEARCH_SPACES[name] with 5-fold stratified CV, refit on the best PR-AUC.

    A space with fewer combinations than n_iter is searched exhaustively.
    """
    space = SEARCH_SPACES[name]
    if all(isinstance(v, list) for v in space.values()):
        n_iter = min(n_iter, int(np.prod([len(v) for v in space.values()])))
    search = RandomizedSearchCV(
        make_pipeline(name, sampler), space, n_iter=n_iter, scoring=SCORING, refit="pr_auc",
        cv=cv_folds(), n_jobs=N_JOBS, random_state=SEED, return_train_score=True,
    )  # fmt: skip
    return search.fit(X, y)


def top_results(search, n: int = 5) -> pd.DataFrame:
    """The n best candidates of a search: their parameters, CV mean ± sd of PR-AUC and
    ROC-AUC, and the train-fold PR-AUC (a large train - CV gap means overfitting)."""
    r = pd.DataFrame(search.cv_results_).sort_values("rank_test_pr_auc").head(n)
    params = pd.json_normalize(r["params"].tolist()).rename(columns=lambda c: c.removeprefix("clf__"))
    out = pd.DataFrame({
        "PR-AUC": r["mean_test_pr_auc"].to_numpy(), "± sd": r["std_test_pr_auc"].to_numpy(),
        "ROC-AUC": r["mean_test_roc_auc"].to_numpy(), "train PR-AUC": r["mean_train_pr_auc"].to_numpy(),
        "fit s": r["mean_fit_time"].to_numpy(),
    })  # fmt: skip
    return pd.concat([params, out], axis=1)


MAX_MODEL_MB = 50


def save_model(model, path: str | Path) -> float:
    """Save with joblib (compressed); returns the size in MB and refuses files over MAX_MODEL_MB."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    size = path.stat().st_size / 1e6
    if size > MAX_MODEL_MB:
        path.unlink()
        raise ValueError(f"model file is {size:.0f} MB, over the {MAX_MODEL_MB} MB limit for the repo and the app")
    return size


def load_model(path: str | Path):
    return joblib.load(path)
