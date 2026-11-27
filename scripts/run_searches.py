"""Run every section D experiment (searches, validation curves, refits, imbalance comparison)
and cache the results in models/cache/, logging each step as it finishes.

The notebook calls the same cached steps (motfail.experiments), so after this script
it re-runs section D in minutes. An interrupted run resumes from the last finished
step. MOTFAIL_RERUN=1 recomputes everything; MOTFAIL_FAST=1 runs the small CI version.

Usage: uv run python scripts/run_searches.py   (about 2 hours on a 20-core, 10 GB laptop)
"""

from __future__ import annotations

from motfail.clean import clean
from motfail.data import make_label
from motfail.experiments import log, run_all
from motfail.features import add_features
from motfail.load import load_history, load_sample
from motfail.pipeline import SEED, split
from motfail.train import FAST, N_JOBS


def main() -> None:
    log(f"section D experiments ({'FAST' if FAST else 'full'} run, {N_JOBS} workers)")
    raw = load_sample().merge(load_history(), on="test_id", how="left", validate="one_to_one")
    raw["fail"] = make_label(raw)
    train_df, val_df, _test_df = split(add_features(clean(raw)[0]), seed=SEED)  # the test rows are not touched
    log(f"data ready: train {len(train_df):,}, validation {len(val_df):,}")
    out = run_all(train_df, val_df)
    for name, s in out["search"].items():
        log(f"{name:7s} CV PR-AUC {s.best_score_:.4f}  best {s.best_params_}")
    log("all section D steps are cached")


if __name__ == "__main__":
    main()
