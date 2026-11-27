"""Single-car predictions for the app: form inputs → model features → probability and reasons.

The form's inputs are turned into a one-row frame shaped like the cleaned data and
passed through the same `add_features` as the notebook, so the app and the analysis
cannot compute a feature differently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from motfail.features import FEATURES, HISTORY_COUNTS, add_features, feature_frame
from motfail.load import (
    load_history,
    load_item_detail,
    load_item_group,
    load_prev_failure_reasons,
)

PREV_RESULTS = {"none": "no MOT in the last 2 years", "P": "passed", "PRS": "failed, fixed within the hour (PRS)",
                "F": "failed"}

LABELS = {
    "vehicle_age": "age", "test_mileage": "mileage", "miles_per_year": "miles per year",
    "cylinder_capacity": "engine size", "fuel_group": "fuel", "colour": "colour", "make": "make",
    "make_model": "make and model", "postcode_area": "postcode area", "test_month": "test month",
    "prev_result": "last MOT result", "has_prev_test": "has an MOT in the last 2 years",
    "days_since_prev": "days since last MOT", "miles_since_prev": "miles since last MOT",
    "mileage_rollback": "mileage went down", "prev_items_A": "advisories at last MOT",
    "prev_items_F": "failure items at last MOT", "prev_items_M": "minor defects at last MOT",
    "prev_items_P": "items fixed at last MOT (PRS)", "prev_dangerous": "dangerous items at last MOT",
}


def row_from_inputs(*, make: str | None, model: str | None, first_use: pd.Timestamp, test_date: pd.Timestamp,
                    mileage: float | None, fuel_type: str | None, cylinder_capacity: float | None,
                    colour: str | None, postcode_area: str | None, prev_result: str = "none",
                    days_since_prev: float | None = None, miles_since_prev: float | None = None,
                    prev_items: dict[str, float] | None = None) -> pd.DataFrame:
    """One car's form inputs → a one-row frame with exactly the model's FEATURES columns.

    Blank inputs stay missing: the model's imputers and missing flags handle them as in
    training. `prev_result` is "none", "P", "F" or "PRS"; with "none" the previous-test
    fields are ignored. `fuel_type` is a DVSA fuel code (PE, DI, HY, ED, EL, ...).
    """
    has_prev = prev_result != "none"
    items = {c: (float((prev_items or {}).get(c, 0)) if has_prev else np.nan) for c in HISTORY_COUNTS}
    miles = float(miles_since_prev) if has_prev and miles_since_prev is not None else np.nan
    raw = pd.DataFrame([{
        "test_date": pd.Timestamp(test_date), "first_use_date": pd.Timestamp(first_use),
        "make": make, "model": model, "colour": colour, "postcode_area": postcode_area, "fuel_type": fuel_type,
        "test_mileage": np.nan if mileage is None else float(mileage),
        "cylinder_capacity": np.nan if cylinder_capacity is None else float(cylinder_capacity),
        "has_prev_test": int(has_prev), "prev_result": prev_result if has_prev else None,
        "days_since_prev": float(days_since_prev) if has_prev and days_since_prev is not None else np.nan,
        "miles_since_prev": miles,
        "mileage_rollback": float(miles < 0) if not np.isnan(miles) else np.nan,
        **items, "fail": 0,
    }])  # fmt: skip
    X, _ = feature_frame(add_features(raw))
    return X


def raw_feature(transformed_name: str) -> str:
    """Map a preprocessor output column (e.g. 'onehot__fuel_group_Diesel',
    'num_flag__missingindicator_test_mileage') back to the input feature it came from."""
    name = transformed_name.split("__", 1)[-1].removeprefix("missingindicator_")
    for feature in sorted(FEATURES, key=len, reverse=True):  # longest first: make_model before make
        if name == feature or name.startswith(feature + "_"):
            return feature
    raise KeyError(transformed_name)


def contributions(model, X: pd.DataFrame) -> pd.DataFrame:
    """Per-input contributions to each prediction, in log-odds (XGBoost's exact TreeSHAP).

    For each row, the contributions plus `base` add up to the log-odds of the predicted
    probability. Columns created from one input (one-hot levels, missing flags) are
    summed back to that input.
    """
    Z = model["pre"].transform(X)
    names = model["pre"].get_feature_names_out()
    raw = model["clf"].get_booster().predict(xgb.DMatrix(np.asarray(Z, dtype=float)), pred_contribs=True)
    per_column = pd.DataFrame(raw[:, :-1], columns=names, index=X.index)
    out = per_column.T.groupby([raw_feature(n) for n in names]).sum().T
    out["base"] = raw[:, -1]
    return out


def failure_reasons(top: int = 15) -> pd.DataFrame:
    """The most common failure reasons at the sample cars' previous tests (notebook B.13)."""
    reasons = load_prev_failure_reasons()
    detail = load_item_detail()[["rfr_id", "rfr_desc", "test_item_id", "test_item_set_section_id"]]
    groups = load_item_group()[["test_item_id", "item_name"]]
    r = reasons.merge(detail, on="rfr_id", how="left", validate="one_to_one")
    r = r.merge(groups.rename(columns={"item_name": "item"}), on="test_item_id", how="left", validate="many_to_one")
    r = r.merge(groups.rename(columns={"test_item_id": "test_item_set_section_id", "item_name": "section"}),
                on="test_item_set_section_id", how="left", validate="many_to_one")
    h = load_history(columns=["prev_items_F", "prev_items_P"])
    n_failed = int(((h["prev_items_F"] + h["prev_items_P"]) > 0).sum())
    top_r = r.nlargest(top, "n_tests")
    return pd.DataFrame({
        "reason": (top_r["item"].str.strip() + ": " + top_r["rfr_desc"].str.strip()).to_numpy(),
        "section": top_r["section"].to_numpy(),
        "share of failed tests %": (100 * top_r["n_tests"] / n_failed).to_numpy(),
    })  # fmt: skip
