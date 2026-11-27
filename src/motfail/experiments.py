"""Section D experiments, computed once and cached on disk.

Every expensive step (a hyper-parameter search, a validation curve, a refit with its
validation predictions) is saved to `models/cache/` as soon as it finishes, so an
interrupted run loses at most one step, and the notebook re-runs in minutes.

Each cached result carries a fingerprint of everything it depends on: the model, its
search space, the rows used (a hash of their index and labels) and the library
versions. If any of these change, the result is recomputed. `MOTFAIL_RERUN=1`
recomputes everything regardless.

The steps run their cross-validation folds in N_JOBS (4) processes. joblib gives each
worker cpu_count / N_JOBS threads for its numerical libraries (5 on this 20-core
laptop), which fills the cores without oversubscribing them. A test with one thread
per worker made a 5-fold KNN run more than 8 times slower (D12), so no limit is set.
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from imblearn.under_sampling import RandomUnderSampler
from joblib import parallel_config
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_validate, train_test_split, validation_curve

from motfail.evaluate import (
    best_threshold,
    calibration_error,
    grouped_permutation_importance,
    ranking_metrics,
    threshold_metrics,
)
from motfail.features import feature_frame
from motfail.load import repo_root
from motfail.pipeline import SEED
from motfail.train import (
    FAST,
    FIT_ALL_TRAIN,
    N_ITER,
    N_JOBS,
    SCORING,
    SEARCH_ROWS,
    SEARCH_SPACES,
    cv_folds,
    make_pipeline,
    tune,
)

CACHE_DIR = repo_root() / "models" / "cache"
RERUN = os.environ.get("MOTFAIL_RERUN") == "1"


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def cv_workers():
    """Parallel CV in N_JOBS processes (loky); joblib shares the cores out between them."""
    return parallel_config(backend="loky")


# ---------------------------------------------------------------- fingerprints and cache
def describe(value) -> str:
    """A stable text form of a parameter value; scipy distributions are described by
    name and arguments (their default repr contains a memory address)."""
    if hasattr(value, "dist") and hasattr(value, "args"):
        return f"{value.dist.name}{tuple(value.args)}"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {describe(v)}" for k, v in sorted(value.items())) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(describe(v) for v in value) + "]"
    return repr(value)


def data_hash(X: pd.DataFrame, y) -> str:
    """Identifies the rows: their index, labels and shape (not every cell, to stay fast)."""
    h = hashlib.sha256()
    h.update(np.asarray(X.index).tobytes())
    h.update(np.asarray(y, dtype=np.int8).tobytes())
    h.update(str(X.shape).encode())
    return h.hexdigest()[:16]


def fingerprint(*parts) -> str:
    text = describe([*parts, sklearn.__version__, xgboost.__version__, FAST])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def cached(name: str, key: str, compute):
    """Return the cached value for `name` if its key matches, else compute, save and return it."""
    path = CACHE_DIR / f"{name}{'-fast' if FAST else ''}.joblib"
    if path.exists() and not RERUN:
        saved = joblib.load(path)
        if saved["key"] == key:
            log(f"{name}: loaded from cache (computed {saved['created']}, took {saved['seconds']:.0f} s)")
            return saved["value"]
        log(f"{name}: cache is out of date, recomputing")
    log(f"{name}: computing")
    start = time.time()
    value = compute()
    seconds = time.time() - start
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"key": key, "value": value, "seconds": seconds, "created": f"{datetime.now():%Y-%m-%d %H:%M}"},
                path, compress=3)
    log(f"{name}: done in {seconds / 60:.1f} min")
    return value


# ---------------------------------------------------------------- the steps
@dataclass
class SearchResult:
    """What the notebook needs from a fitted RandomizedSearchCV (without the fitted models)."""

    name: str
    best_params_: dict
    best_score_: float
    cv_results_: dict = field(repr=False)


def run_search(name: str, X: pd.DataFrame, y, n_iter: int = N_ITER) -> SearchResult:
    def compute():
        with cv_workers():
            search = tune(name, X, y, n_iter=n_iter)
        return SearchResult(name, search.best_params_, float(search.best_score_), search.cv_results_)

    key = fingerprint("search", name, SEARCH_SPACES[name], n_iter, data_hash(X, y))
    return cached(f"search_{name}", key, compute)


def run_curve(name: str, best_params: dict, param: str, values: list, X: pd.DataFrame, y) -> pd.DataFrame:
    """Train and CV PR-AUC (mean and sd over 5 folds) as one parameter varies."""

    def compute():
        pipe = make_pipeline(name).set_params(**best_params)
        with cv_workers():
            train_sc, cv_sc = validation_curve(pipe, X, y, param_name=param, param_range=values, cv=cv_folds(),
                                               scoring="average_precision", n_jobs=N_JOBS)
        return pd.DataFrame({"value": values,
                             "train": train_sc.mean(axis=1), "train sd": train_sc.std(axis=1),
                             "CV": cv_sc.mean(axis=1), "CV sd": cv_sc.std(axis=1)})

    key = fingerprint("curve", name, best_params, param, values, data_hash(X, y))
    return cached(f"curve_{name}", key, compute)


def run_refit(name: str, best_params: dict, X_fit: pd.DataFrame, y_fit, X_val: pd.DataFrame) -> dict:
    """Refit the tuned pipeline and score the validation rows.

    Returns the validation probabilities and the fit/predict times (the fitted model
    itself is not kept: section E refits the final model with calibration). For the
    forest it also returns the out-of-bag PR-AUC on the fitted rows.
    """

    def compute():
        pipe = make_pipeline(name).set_params(**best_params)
        if name in ("forest", "xgb"):
            pipe.set_params(clf__n_jobs=-1)  # one model, threads share its memory: use every core
        start = time.time()
        pipe.fit(X_fit, y_fit)
        fit_s = time.time() - start
        start = time.time()
        p_val = pipe.predict_proba(X_val)[:, 1].astype("float32")
        out = {"p_val": p_val, "fit_s": fit_s, "predict_s": time.time() - start, "fit_rows": len(X_fit)}
        if name == "forest":
            out["oob_pr_auc"] = float(average_precision_score(y_fit, pipe["clf"].oob_decision_function_[:, 1]))
        return out

    key = fingerprint("refit", name, best_params, data_hash(X_fit, y_fit), data_hash(X_val, np.zeros(len(X_val))))
    return cached(f"refit_{name}", key, compute)


def run_imbalance(name: str, best_params: dict, variants: dict, X: pd.DataFrame, y,
                  X_val: pd.DataFrame, y_val) -> pd.DataFrame:
    """D.7: for each imbalance variant (name -> (sampler or None, extra params)), the 5-fold
    CV ranking scores on X, y and, after fitting on X, y, the validation F2 at its own
    F2-max threshold, Brier score and mean predicted probability."""

    def compute():
        rows = []
        for variant, (sampler, extra) in variants.items():
            pipe = make_pipeline(name, sampler).set_params(**best_params, **extra)
            with cv_workers():
                r = cross_validate(pipe, X, y, cv=cv_folds(), scoring=SCORING, n_jobs=N_JOBS)
            p = pipe.fit(X, y).predict_proba(X_val)[:, 1]
            thr = best_threshold(y_val, p)
            rows.append({"model": name, "imbalance": variant,
                         "CV PR-AUC": r["test_pr_auc"].mean(), "± sd": r["test_pr_auc"].std(),
                         "CV ROC-AUC": r["test_roc_auc"].mean(),
                         "val F2 (own threshold)": threshold_metrics(y_val, p, thr)["f2"], "threshold": thr,
                         "val Brier": ranking_metrics(y_val, p)["brier"], "mean p": float(p.mean())})
            log(f"  {name} / {variant}: CV PR-AUC {rows[-1]['CV PR-AUC']:.4f}")
        return pd.DataFrame(rows)

    key = fingerprint("imbalance", name, best_params, sorted(variants), describe({k: v[1] for k, v in variants.items()}),
                      data_hash(X, y), data_hash(X_val, y_val))
    return cached(f"imbalance_{name}", key, compute)


# ---------------------------------------------------------------- the whole of section D
# One parameter per model for the validation curve (the others stay at the search's best)
CURVES = {
    "logreg": ("clf__C", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]),
    "knn": ("clf__n_neighbors", [5, 15, 25, 51, 101, 201]),
    "tree": ("clf__max_depth", [4, 6, 8, 10, 12, 16, 20]),
    "xgb": ("clf__max_depth", [2, 3, 4, 5, 6, 8]),
}
TUNED = ["logreg", "knn", "gnb", "tree", "forest", "xgb"]


def search_rows(train_df: pd.DataFrame) -> pd.DataFrame:
    """The stratified training subsample (SEARCH_ROWS) every hyper-parameter search uses."""
    search_df, _ = train_test_split(train_df, train_size=SEARCH_ROWS, stratify=train_df["fail"], random_state=SEED)
    return search_df


def weighting_params(name: str, y) -> dict | None:
    """Class weighting for D.7; None for models without it (KNN, naive Bayes)."""
    if name == "xgb":
        y = np.asarray(y)
        return {"clf__scale_pos_weight": float((y == 0).sum() / (y == 1).sum())}
    if name in ("logreg", "tree", "forest"):
        return {"clf__class_weight": "balanced"}
    return None


def imbalance_variants(name: str, y) -> dict:
    variants = {"none": (None, {}), "undersampling": (RandomUnderSampler(random_state=SEED), {})}
    weights = weighting_params(name, y)
    if weights is not None:
        variants["weighting"] = (None, weights)
    return variants


def run_all(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    """Every section D step in notebook order; each step is cached, so a rerun resumes."""
    X_s, y_s = feature_frame(search_rows(train_df))
    X_train, y_train = feature_frame(train_df)
    X_val, y_val = feature_frame(val_df)
    out = {"search": {}, "curve": {}, "refit": {}, "imbalance": {}}
    for name in TUNED:
        out["search"][name] = run_search(name, X_s, y_s)
        best = out["search"][name].best_params_
        if name in CURVES:
            out["curve"][name] = run_curve(name, best, *CURVES[name], X_s, y_s)
        X_fit, y_fit = (X_train, y_train) if FIT_ALL_TRAIN and name != "knn" else (X_s, y_s)
        out["refit"][name] = run_refit(name, best, X_fit, y_fit, X_val)
    ranked = sorted(TUNED, key=lambda n: out["search"][n].best_score_, reverse=True)
    for name in ranked[:2]:
        out["imbalance"][name] = run_imbalance(name, out["search"][name].best_params_,
                                               imbalance_variants(name, y_s), X_s, y_s, X_val, y_val)
    return out


# ---------------------------------------------------------------- section E
def run_calibration(name: str, best_params: dict, X: pd.DataFrame, y, X_val: pd.DataFrame, y_val) -> dict:
    """E.1: the model uncalibrated vs sigmoid and isotonic calibration (CalibratedClassifierCV,
    5-fold on X, y), scored on validation. Returns a metrics table and the validation
    probabilities of each method (for the reliability diagram)."""

    def compute():
        base = make_pipeline(name).set_params(**best_params)
        if name in ("forest", "xgb"):
            base.set_params(clf__n_jobs=-1)
        methods = {"none": base,
                   "sigmoid": CalibratedClassifierCV(base, method="sigmoid", cv=cv_folds()),
                   "isotonic": CalibratedClassifierCV(base, method="isotonic", cv=cv_folds())}
        rows, probs = [], {}
        for method, model in methods.items():
            start = time.time()
            model.fit(X, y)
            fit_s = time.time() - start
            p = probs[method] = model.predict_proba(X_val)[:, 1].astype("float32")
            rm = ranking_metrics(y_val, p)
            ece, worst = calibration_error(y_val, p)
            rows.append({"calibration": method, "Brier": rm["brier"], "log loss": rm["log_loss"],
                         "PR-AUC": rm["pr_auc"], "ECE": ece, "worst bin gap": worst,
                         "mean p": float(p.mean()), "fit s": fit_s})
            log(f"  calibration {method}: Brier {rm['brier']:.5f}, ECE {ece:.4f}")
        return {"table": pd.DataFrame(rows).set_index("calibration"), "p_val": probs}

    key = fingerprint("calibration", name, best_params, data_hash(X, y), data_hash(X_val, y_val))
    return cached(f"calibration_{name}", key, compute)


def run_test(name: str, best_params: dict, X_fit: pd.DataFrame, y_fit, X_test: pd.DataFrame) -> np.ndarray:
    """E.3 only: refit a tuned model exactly as in run_refit and return its test probabilities.
    Called once every choice is fixed; nothing is tuned on its output."""

    def compute():
        pipe = make_pipeline(name).set_params(**best_params)
        if name in ("forest", "xgb"):
            pipe.set_params(clf__n_jobs=-1)
        return pipe.fit(X_fit, y_fit).predict_proba(X_test)[:, 1].astype("float32")

    key = fingerprint("test", name, best_params, data_hash(X_fit, y_fit), data_hash(X_test, np.zeros(len(X_test))))
    return cached(f"test_{name}", key, compute)


def run_fit_predict(tag: str, name: str, best_params: dict, X_fit: pd.DataFrame, y_fit,
                    X_eval: pd.DataFrame) -> np.ndarray:
    """Fit a tuned model on the given rows/labels and return probabilities for X_eval
    (E.6 robustness checks: another target definition, a time-based split)."""

    def compute():
        pipe = make_pipeline(name).set_params(**best_params)
        if name in ("forest", "xgb"):
            pipe.set_params(clf__n_jobs=-1)
        return pipe.fit(X_fit, y_fit).predict_proba(X_eval)[:, 1].astype("float32")

    key = fingerprint("fit_predict", tag, name, best_params, data_hash(X_fit, y_fit),
                      data_hash(X_eval, np.zeros(len(X_eval))))
    return cached(f"{tag}_{name}", key, compute)


def run_importance(name: str, best_params: dict, X_fit: pd.DataFrame, y_fit, X_val: pd.DataFrame, y_val,
                   groups: dict[str, list[str]], n_repeats: int = 5) -> pd.DataFrame:
    """E.4: grouped permutation importance (PR-AUC drop) on validation for a refitted model."""

    def compute():
        pipe = make_pipeline(name).set_params(**best_params)
        if name in ("forest", "xgb"):
            pipe.set_params(clf__n_jobs=-1)
        pipe.fit(X_fit, y_fit)
        return grouped_permutation_importance(lambda X: pipe.predict_proba(X)[:, 1], X_val, y_val, groups,
                                              n_repeats=n_repeats, seed=SEED)

    key = fingerprint("importance", name, best_params, groups, n_repeats, data_hash(X_fit, y_fit),
                      data_hash(X_val, y_val))
    return cached(f"importance_{name}", key, compute)
