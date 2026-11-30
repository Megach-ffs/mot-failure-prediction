# MOT failure prediction

[![CI](https://github.com/Megach-ffs/mot-failure-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Megach-ffs/mot-failure-prediction/actions/workflows/ci.yml)

**Live app:** https://mot-failure-prediction.streamlit.app/

Predicting whether a car in Great Britain will **fail its annual MOT test**, using only facts known *before* the test: vehicle age, mileage, make and model, fuel type, engine size, region and the car's previous MOT result.

The project has two audiences:
- **Car buyers and owners:** "How likely is this car to fail, and why?"
- **Road-safety analysts:** "Which vehicles and regions fail most?"

The project is an end-to-end pipeline (data → EDA → preparation → models → evaluation) in a reproducible Jupyter notebook, with an interactive multi-page Streamlit app.

> Status (November 2026): complete end to end.
> - **Notebook** (`notebooks/MLDA_CW1.ipynb`): A data and joins, B EDA, C preparation, D modelling (six model families tuned with 5-fold CV, imbalance comparison, validation selection), E evaluation (calibration, a cost-based threshold, the test set scored once, importance, fairness, robustness).
> - **Final model:** XGBoost. On 149,944 unseen tests: PR-AUC 0.490 (random: 0.281), ROC-AUC 0.717, calibrated probabilities (ECE 0.0035); at the cost-based threshold 0.25 it finds 73% of failing cars.
> - **App:** Home, Explore, Preprocessing, Train (fit a model live), Predict (one car's probability with its main drivers), Evaluate (test results, curves, threshold explorer).

## Data
DVSA *Anonymised MOT tests and results*: 2025 test result extracts, joined with the 2023 and 2024 result and test-item (defect) extracts for each car's previous test (2-year look-back). How the files were built, the sampling rules and the data-quality findings are in `data/SOURCE.md`.
Source: https://www.data.gov.uk/dataset/c63fca52-ae4c-4b75-bab5-8b4735e1a4c9/anonymised-mot-tests-and-results

Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

## Setup
Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is installed automatically.

```bash
git clone https://github.com/Megach-ffs/mot-failure-prediction.git
cd mot-failure-prediction
uv sync                                   # exact versions from uv.lock
uv run pytest                             # run the test suite
uv run jupyter lab notebooks/MLDA_CW1.ipynb   # the analysis notebook
uv run streamlit run app/Home.py          # start the app
```

**Re-running the notebook.** The section D searches take about 80 minutes, so their results are cached in `models/cache/` (each with a fingerprint of its inputs; a changed input is recomputed). With the cache the notebook runs in about 5 minutes. To recompute everything: `MOTFAIL_RERUN=1 uv run python scripts/run_searches.py`, then run the notebook. `MOTFAIL_FAST=1` runs a small version (used by CI).

**Docker.** `docker build -t mot-failure . && docker run -p 8501:8501 mot-failure`, then open http://localhost:8501.

If you prefer pip: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`. That installs what the app needs; to run the notebook too, add `pip install jupyterlab`. Run everything from the repository root.

## Repository layout
```
notebooks/MLDA_CW1.ipynb   the analysis: A data and joins, B EDA, C preparation, D modelling, E evaluation
src/motfail/               the shared code, imported by the notebook, the app and the scripts
  sources.py, data.py, sampling.py, history.py   reading the DVSA extracts, the sample, previous-test history
  clean.py, features.py, pipeline.py             cleaning rules, engineered features, split and preprocessing
  train.py, experiments.py                       model zoo, tuning, cached section D/E experiments
  evaluate.py, predict.py                        metrics, thresholds, bootstrap; single-car predictions
  load.py, app_data.py, ui.py, stats.py          file loading, app helpers, Cramér's V
app/                       Streamlit app: Home.py and pages/ (Explore, Preprocessing, Train, Predict, Evaluate)
scripts/                   rebuild the data (build_dataset, make_sample, build_history, make_app_data) and the experiments (run_searches)
data/                      processed analysis files, app sample, DVSA lookups; SOURCE.md documents every file
models/                    final_model.joblib, metrics.json, cache/ (section D/E results)
tests/                     pytest suite (pipeline, leakage guard, metrics, app pages)
```

## Licence
Code: MIT (see `LICENSE`). Data: Open Government Licence v3.0.
