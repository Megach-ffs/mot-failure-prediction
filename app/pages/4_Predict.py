"""Predict: one car's probability of failing its MOT, and what drives it."""

from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from motfail.evaluate import cost_threshold
from motfail.features import FEATURES
from motfail.predict import (
    LABELS,
    PREV_RESULTS,
    contributions,
    failure_reasons,
    row_from_inputs,
)
from motfail.ui import OGL_NOTE, get_metrics, get_model, get_sample

st.set_page_config(page_title="Predict · MOT failure", page_icon="🔮", layout="wide")
st.title("🔮 Will this car fail its MOT?")
st.caption("Enter what you know about the car. Leave mileage or engine size at 0 if you do not know them: "
           "the model handles gaps the way it did in training.")

df = get_sample()
model = get_model()
metrics = get_metrics()
FUELS = {"Petrol": "PE", "Diesel": "DI", "Hybrid (petrol)": "HY", "Hybrid (diesel)": "ED", "Electric": "EL",
         "Other (e.g. LPG)": "LP"}
UNKNOWN = "(don't know)"


@st.cache_data(show_spinner=False)
def reasons() -> pd.DataFrame:
    return failure_reasons(15)


@st.cache_data(show_spinner="Scoring the reference sample…")
def sample_scores() -> np.ndarray:
    """The model's probabilities for the 100k app sample, sorted, to place a car among others."""
    X = df[FEATURES].copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
    return np.sort(get_model().predict_proba(X)[:, 1])


makes = df["make"].value_counts().index.tolist()
with st.form("car"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("The car")
        make = st.selectbox("Make", makes, index=makes.index("FORD") if "FORD" in makes else 0)
        models_for_make = (df.loc[df["make"] == make, "make_model"].dropna().str.split(" | ", regex=False).str[1]
                           .value_counts().index.tolist())
        model_name = st.selectbox("Model", [*models_for_make, UNKNOWN])
        year = st.number_input("First registered (year)", min_value=1950, max_value=date.today().year,
                               value=2015, step=1)
        month = st.selectbox("…and month", list(range(1, 13)), index=5)
        fuel = st.selectbox("Fuel", list(FUELS))
        engine = st.number_input("Engine size in cc (0 = unknown or electric)", min_value=0, max_value=10_000,
                                 value=1400, step=100)
        colours = df["colour"].value_counts().index.tolist()
        colour = st.selectbox("Colour", [*colours, UNKNOWN])
    with c2:
        st.subheader("The test")
        test_day = st.date_input("Test date", value=date.today())
        mileage = st.number_input("Mileage now (0 = unknown)", min_value=0, max_value=500_000, value=70_000,
                                  step=1_000)
        areas = sorted(df["postcode_area"].dropna().unique())
        area = st.selectbox("Postcode area of the test station (e.g. LS = Leeds)", [*areas, UNKNOWN])
        cost_ratio = st.slider("How much worse is a missed fail than a false alarm? (cost ratio c)", 1.0, 5.0,
                               float(metrics["cost_ratio"]), 0.5,
                               help="The car is flagged when its probability is at least 1/(1+c): c = 3 gives 0.25.")
    with c3:
        st.subheader("Its last MOT (public MOT history)")
        prev = st.radio("Result", list(PREV_RESULTS), format_func=PREV_RESULTS.get, index=1)
        days = st.number_input("Days since that test", 2, 730, 365)
        miles = st.number_input("Miles driven since then (negative if the reading went down)", -100_000, 100_000,
                                7_000, step=500)
        n_a = st.number_input("Advisories", 0, 40, 1)
        n_f = st.number_input("Failure items", 0, 40, 0)
        n_m = st.number_input("Minor defects", 0, 20, 0)
        n_p = st.number_input("Items fixed at the station (PRS)", 0, 20, 0)
        n_d = st.number_input("Dangerous items", 0, 20, 0)
    st.form_submit_button("Predict", type="primary")

X = row_from_inputs(
    make=make, model=None if model_name == UNKNOWN else model_name,
    first_use=pd.Timestamp(year=int(year), month=int(month), day=15), test_date=pd.Timestamp(test_day),
    mileage=None if mileage == 0 else mileage, fuel_type=FUELS[fuel],
    cylinder_capacity=None if engine == 0 else engine, colour=None if colour == UNKNOWN else colour,
    postcode_area=None if area == UNKNOWN else area, prev_result=prev, days_since_prev=days, miles_since_prev=miles,
    prev_items={"prev_items_A": n_a, "prev_items_F": n_f, "prev_items_M": n_m, "prev_items_P": n_p,
                "prev_dangerous": n_d},
)
if X.loc[0, "vehicle_age"] < 0:
    st.error("The first registration date is after the test date.")
    st.stop()

p = float(model.predict_proba(X)[0, 1])
t = cost_threshold(cost_ratio)
base_rate = metrics["test_fail_rate"]
scores = sample_scores()
riskier_than = float(np.searchsorted(scores, p) / len(scores))
cal = metrics["calibration"]
worst_gap = max(abs(o - m) for o, m in zip(cal["observed"], cal["mean_predicted"], strict=True))

st.divider()
k1, k2, k3 = st.columns(3)
points = round(100 * (p - base_rate))
k1.metric("Probability of failing", f"{p:.0%}",  # red arrow up = riskier than average; none when equal
          delta=f"{points:+d} points vs the average car" if points else None, delta_color="inverse")
k2.metric("Riskier than", f"{riskier_than:.0%} of cars", help="Among the 100,000 tested cars of the 2025 app sample.")
flagged = p >= t
k3.metric(f"Decision at threshold {t:.2f} (c = {cost_ratio:g})", "Flag: likely fail" if flagged else "Likely pass")
if flagged:
    st.warning(f"At your cost ratio this car is worth checking before the test or the purchase: its probability "
               f"({p:.0%}) is above the threshold {t:.2f}. Start with the cheap checks below.")
st.caption(f"The probabilities are calibrated: on unseen test cars, each tenth of predictions was within "
           f"{100 * worst_gap:.1f} points of the real fail rate. Average fail rate: {base_rate:.1%}.")

left, right = st.columns([1.3, 1])
with left:
    st.subheader("What drives this prediction")
    c = contributions(model, X).iloc[0].drop("base")
    top = c.reindex(c.abs().sort_values(ascending=False).index[:6])
    show = pd.DataFrame({"factor": [LABELS.get(i, i) for i in top.index], "effect": top.to_numpy()})
    show["direction"] = np.where(show["effect"] > 0, "raises the risk", "lowers the risk")
    fig = px.bar(show.iloc[::-1], x="effect", y="factor", color="direction", orientation="h",
                 color_discrete_map={"raises the risk": "#c44e52", "lowers the risk": "#55a868"},
                 labels={"effect": "effect on the log-odds of failing", "factor": ""})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Each bar is that input's exact contribution to this car's prediction, measured against an average "
               "car (TreeSHAP, built into XGBoost). The six largest are shown.")
with right:
    st.subheader("Cheap checks before the test")
    r = reasons()
    cheap = r[r["section"].str.contains("Tyres|Lamps|Visibility", regex=True, na=False)].head(6)
    for _, row in cheap.iterrows():
        st.markdown(f"- **{row['reason']}** ({row['share of failed tests %']:.1f}% of failed tests)")
    st.caption("The most common failure reasons at previous tests (notebook B.13) that an owner can check for free.")

st.info("A prediction, not an inspection: much of what fails a car on the day (a blown bulb, worn tyres) is not in "
        f"its record. The model ranks cars well (ROC-AUC {metrics['test']['roc_auc']:.2f} on unseen tests) but "
        "cannot see the car itself.")
st.caption(OGL_NOTE)
