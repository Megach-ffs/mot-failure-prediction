"""Single-car predictions: form inputs → features → probability and explanation."""

import numpy as np
import pandas as pd
import pytest

from motfail.features import FEATURES
from motfail.load import repo_root
from motfail.predict import contributions, failure_reasons, raw_feature, row_from_inputs
from motfail.train import load_model

MODEL = repo_root() / "models" / "final_model.joblib"


def _car(**changes):
    car = {"make": "FORD", "model": "FIESTA", "first_use": pd.Timestamp("2014-06-01"),
           "test_date": pd.Timestamp("2025-06-15"), "mileage": 80_000, "fuel_type": "PE",
           "cylinder_capacity": 1242, "colour": "BLUE", "postcode_area": "LS", "prev_result": "P",
           "days_since_prev": 365, "miles_since_prev": 7_000, "prev_items": {"prev_items_A": 2}}
    car.update(changes)
    return row_from_inputs(**car)


def test_row_has_exactly_the_model_features():
    X = _car()
    assert list(X.columns) == FEATURES and len(X) == 1
    assert X.loc[0, "vehicle_age"] == pytest.approx((pd.Timestamp("2025-06-15") - pd.Timestamp("2014-06-01")).days / 365.25)
    assert X.loc[0, "make_model"] == "FORD | FIESTA"
    assert X.loc[0, "fuel_group"] == "Petrol" and X.loc[0, "test_month"] == "6"
    assert X.loc[0, "prev_items_A"] == 2 and X.loc[0, "prev_items_F"] == 0
    assert X.loc[0, "mileage_rollback"] == 0


def test_no_previous_test_ignores_the_history_fields():
    X = _car(prev_result="none", days_since_prev=400, miles_since_prev=-50, prev_items={"prev_items_F": 3})
    assert X.loc[0, "prev_result"] == "none" and X.loc[0, "has_prev_test"] == 0
    assert np.isnan(X.loc[0, "days_since_prev"]) and np.isnan(X.loc[0, "miles_since_prev"])
    assert X.loc[0, "prev_items_F"] == 0 and X.loc[0, "mileage_rollback"] == 0


def test_rollback_is_derived_from_a_negative_mileage_change():
    assert _car(miles_since_prev=-500).loc[0, "mileage_rollback"] == 1


@pytest.mark.parametrize("change", [
    {"mileage": None},                                                # blank mileage
    {"make": "NEVER SEEN MAKE", "model": "X1"},                       # unseen make and model
    {"first_use": pd.Timestamp("2023-09-01"), "prev_result": "none"},  # under 3 years, first MOT
    {"cylinder_capacity": None, "fuel_type": "EL", "colour": None, "postcode_area": None},
])
def test_awkward_inputs_still_give_a_probability(change):
    model = load_model(MODEL)
    p = model.predict_proba(_car(**change))[0, 1]
    assert 0 < p < 1


def test_contributions_add_up_to_the_prediction():
    model = load_model(MODEL)
    X = pd.concat([_car(), _car(mileage=None, prev_result="F", prev_items={"prev_items_F": 4})], ignore_index=True)
    c = contributions(model, X)
    assert set(c.columns) == set(FEATURES) | {"base"}
    p = model.predict_proba(X)[:, 1]
    assert np.allclose(c.sum(axis=1), np.log(p / (1 - p)), atol=1e-4)


def test_a_failed_previous_test_raises_the_risk():
    model = load_model(MODEL)
    passed = model.predict_proba(_car(prev_result="P"))[0, 1]
    failed = model.predict_proba(_car(prev_result="F", prev_items={"prev_items_F": 3}))[0, 1]
    assert failed > passed


@pytest.mark.parametrize(("name", "feature"), [
    ("onehot__fuel_group_Diesel", "fuel_group"),
    ("num_flag__missingindicator_test_mileage", "test_mileage"),
    ("high__make_model", "make_model"),
    ("high__make", "make"),
    ("onehot__prev_result_none", "prev_result"),
    ("num__prev_items_A", "prev_items_A"),
])
def test_raw_feature_mapping(name, feature):
    assert raw_feature(name) == feature


def test_failure_reasons_match_notebook_b13():
    r = failure_reasons(5)
    assert r.loc[0, "reason"].startswith("Tread depth")
    assert r.loc[0, "share of failed tests %"] == pytest.approx(8.5, abs=0.05)
