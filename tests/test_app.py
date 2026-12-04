"""Smoke tests for the Streamlit app (run headless with streamlit.testing)."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from motfail.app_data import (
    APP_COLUMNS,
    load_app_sample,
    load_cleaning_report,
    sample_path,
)

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "app" / "Home.py"
PAGES = sorted((ROOT / "app" / "pages").glob("*.py"))


def test_five_pages_exist():
    assert [p.name for p in PAGES] == [
        "1_Explore.py",
        "2_Preprocessing.py",
        "3_Train.py",
        "4_Predict.py",
        "5_Evaluate.py",
    ]


def test_home_runs():
    at = AppTest.from_file(str(HOME), default_timeout=60).run()
    assert not at.exception
    assert any(m.label == "Tests in sample" for m in at.metric)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_each_page_runs(page):
    at = AppTest.from_file(str(page), default_timeout=60).run()
    assert not at.exception


def test_home_shows_error_when_sample_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("MOTFAIL_APP_SAMPLE", str(tmp_path / "missing.parquet"))
    at = AppTest.from_file(str(HOME), default_timeout=60).run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "make_app_data.py" in at.error[0].value


def test_load_app_sample_has_features_split_and_age_band():
    df = load_app_sample()
    assert set(APP_COLUMNS) | {"age_band"} <= set(df.columns)
    assert set(df["fail"].unique()) <= {0, 1}
    assert df["vehicle_age"].min() >= 0
    assert set(df["split"].unique()) == {"train", "validation", "test"}


def test_cleaning_report_matches_the_rules():
    from motfail.clean import RULES

    report = load_cleaning_report()
    assert report["step"].tolist() == [r.step for r in RULES]
    assert int(report["rows_before"].iloc[0]) == 1_000_000


def test_load_app_sample_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_app_data.py"):
        load_app_sample(tmp_path / "nope.parquet")


def test_app_sample_within_limits():
    assert sample_path().stat().st_size <= 20 * 1024 * 1024
    assert len(pd.read_parquet(sample_path(), columns=["test_id"])) <= 200_000


def test_home_shows_error_when_sample_corrupt(monkeypatch, tmp_path):
    bad = tmp_path / "corrupt.parquet"
    bad.write_bytes(b"not a parquet file")
    monkeypatch.setenv("MOTFAIL_APP_SAMPLE", str(bad))
    at = AppTest.from_file(str(HOME), default_timeout=60).run()
    assert not at.exception
    assert len(at.error) >= 1


def test_explore_filters_work():
    at = AppTest.from_file(str(ROOT / "app" / "pages" / "1_Explore.py"), default_timeout=60).run()
    at.sidebar.multiselect[1].select("FORD").run()  # make
    at.sidebar.slider[0].set_value((3, 10)).run()  # age
    assert not at.exception
    assert at.metric[0].label == "Tests in selection"
    n = int(at.metric[0].value.replace(",", ""))
    assert 0 < n < 100_000


def test_preprocessing_controls_work():
    at = AppTest.from_file(str(ROOT / "app" / "pages" / "2_Preprocessing.py"), default_timeout=60).run()
    for option in ["z-score (StandardScaler)", "min-max", "log(1 + x)"]:
        at.radio[0].set_value(option).run()
        assert not at.exception
    at.slider[0].set_value(300).run()
    assert not at.exception
    assert at.metric[0].value == "1,000,000"


def _page(name):
    return str(ROOT / "app" / "pages" / name)


def test_predict_gives_a_probability_and_handles_unknowns():
    at = AppTest.from_file(_page("4_Predict.py"), default_timeout=120).run()
    assert not at.exception
    first = at.metric[0].value
    assert first.endswith("%") and 0 <= int(first.rstrip("%")) <= 100
    at.number_input[1].set_value(0)  # engine size unknown
    at.number_input[2].set_value(0)  # mileage unknown
    at.button[0].click().run()
    assert not at.exception
    assert at.metric[0].value.endswith("%")
    assert any("Cheap checks" in s.value for s in at.subheader)


def test_predict_raises_risk_after_a_failed_mot():
    at = AppTest.from_file(_page("4_Predict.py"), default_timeout=120).run()
    passed = int(at.metric[0].value.rstrip("%"))
    at.radio[0].set_value("F")
    at.number_input[7].set_value(4)  # failure items at the last MOT
    at.button[0].click().run()
    assert not at.exception
    assert int(at.metric[0].value.rstrip("%")) > passed


def test_evaluate_threshold_explorer_matches_the_saved_counts():
    from motfail.app_data import load_metrics

    m = load_metrics()
    at = AppTest.from_file(_page("5_Evaluate.py"), default_timeout=60).run()
    assert not at.exception
    at.slider[1].set_value(0.0).run()  # threshold 0: every car is flagged
    recall = next(x for x in at.metric if x.label.startswith("Recall (fails"))
    assert recall.value == "100.0%"
    flagged = next(x for x in at.metric if x.label == "Cars flagged")
    assert flagged.value == "100.0%"
    assert sum(m["hist"]["fail"]) + sum(m["hist"]["pass"]) == m["test_rows"]


def test_train_page_warns_when_a_tree_overfits():
    at = AppTest.from_file(_page("3_Train.py"), default_timeout=180).run()
    assert not at.exception
    at.radio[0].set_value("tree").run()
    at.slider[0].set_value(20)
    at.select_slider[0].set_value(1).run()
    assert not at.exception
    assert any("Overfitting" in w.value for w in at.warning)


def test_explore_full_selection_matches_home_and_shows_no_arrow():
    at = AppTest.from_file(_page("1_Explore.py"), default_timeout=60).run()
    assert not at.exception
    tests = next(m for m in at.metric if m.label == "Tests in selection")
    assert tests.value == "100,000"  # the same sample as the Home page, unknown ages included
    rate = next(m for m in at.metric if m.label == "Fail rate in selection")
    assert rate.delta is None or rate.delta == ""


def test_home_no_longer_says_models_are_to_be_trained():
    at = AppTest.from_file(str(HOME), default_timeout=60).run()
    assert not any("once the" in m.value for m in at.markdown)
