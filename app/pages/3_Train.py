"""Train: fit a model live on the app sample with your own settings, and compare it with the final model."""

import time

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from motfail.evaluate import ranking_metrics, threshold_metrics
from motfail.features import FEATURES
from motfail.train import make_pipeline
from motfail.ui import OGL_NOTE, get_metrics, get_model, get_sample

st.set_page_config(page_title="Train · MOT failure", page_icon="🏋️", layout="wide")
st.title("🏋️ Train a model yourself")
st.caption("Fits on the app sample's training rows (about 70,000 cars) and scores its validation rows "
           "(about 15,000). The same preprocessing as the notebook is used (C.6).")

df = get_sample()


def frame(part: str) -> tuple[pd.DataFrame, np.ndarray]:
    rows = df[df["split"] == part]
    X = rows[FEATURES].copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
    return X, rows["fail"].to_numpy()


@st.cache_resource(show_spinner="Training…", max_entries=20)
def fit(name: str, params: tuple) -> tuple:
    X, y = frame("train")
    pipe = make_pipeline(name).set_params(**dict(params))
    start = time.time()
    pipe.fit(X, y)
    return pipe, time.time() - start


MODELS = {"logreg": "Logistic regression", "tree": "Decision tree", "xgb": "XGBoost (gradient boosting)"}
left, right = st.columns([1, 2])
with left:
    name = st.radio("Model", list(MODELS), format_func=MODELS.get, index=2)
    if name == "logreg":
        params = {"clf__C": 10 ** st.slider("log10 of C (inverse penalty strength)", -3.0, 2.0, -2.0, 0.5)}
        st.caption("Smaller C = stronger L2 penalty. With this much data the score barely moves (notebook D.3).")
    elif name == "tree":
        params = {"clf__max_depth": st.slider("max_depth", 2, 20, 8),
                  "clf__min_samples_leaf": st.select_slider("min_samples_leaf", [1, 10, 50, 100, 300, 1000], 100)}
        st.caption("Deep trees with tiny leaves memorise the training rows: watch the train/validation gap.")
    else:
        params = {"clf__n_estimators": st.slider("number of trees", 50, 800, 300, 50),
                  "clf__max_depth": st.slider("max_depth", 1, 10, 4),
                  "clf__learning_rate": st.select_slider("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0], 0.05),
                  "clf__n_jobs": 2}
        tuned = get_metrics()["params"]
        st.caption(f"The tuned final model uses {tuned['n_estimators']} trees, depth {tuned['max_depth']}, "
                   f"learning rate {tuned['learning_rate']:.3f} (notebook D.6).")
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.25, 0.05)

pipe, seconds = fit(name, tuple(sorted(params.items())))
X_tr, y_tr = frame("train")
X_va, y_va = frame("validation")
p_tr, p_va = pipe.predict_proba(X_tr)[:, 1], pipe.predict_proba(X_va)[:, 1]
p_final = get_model().predict_proba(X_va)[:, 1]
r_tr, r_va, r_final = ranking_metrics(y_tr, p_tr), ranking_metrics(y_va, p_va), ranking_metrics(y_va, p_final)
tm = threshold_metrics(y_va, p_va, threshold)

with right:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Validation PR-AUC", f"{r_va['pr_auc']:.3f}", delta=f"{r_va['pr_auc'] - r_final['pr_auc']:+.3f} vs final")
    k2.metric("Validation ROC-AUC", f"{r_va['roc_auc']:.3f}", delta=f"{r_va['roc_auc'] - r_final['roc_auc']:+.3f} vs final")
    k3.metric("Train PR-AUC", f"{r_tr['pr_auc']:.3f}", help="A large gap above the validation score means overfitting.")
    k4.metric("Fit time", f"{seconds:.1f} s")
    gap = r_tr["pr_auc"] - r_va["pr_auc"]
    if gap > 0.05:
        st.warning(f"Overfitting: the train score is {gap:.2f} above validation. Try a smaller depth or larger leaves.")
    st.caption("'vs final' compares with the notebook's final model on the same validation cars. The final model "
               "was trained on 700k cars, so a model trained on 70k here will usually score a little lower.")
    a, b = st.columns(2)
    with a:
        cm = pd.DataFrame([[tm["tn"], tm["fp"]], [tm["fn"], tm["tp"]]], index=["actually passed", "actually failed"],
                          columns=["predicted pass", "predicted fail"])
        st.markdown(f"**Confusion matrix at threshold {threshold:.2f}** (validation)")
        st.dataframe(cm.style.format("{:,}"), use_container_width=True)
        st.markdown(f"Recall **{tm['recall']:.1%}** · precision **{tm['precision']:.1%}** · F2 **{tm['f2']:.3f}** · "
                    f"MCC **{tm['mcc']:.3f}**")
    with b:
        hist = pd.DataFrame({"probability": p_va, "outcome": np.where(y_va == 1, "failed", "passed")})
        fig = px.histogram(hist, x="probability", color="outcome", nbins=40, barmode="overlay", opacity=0.6,
                           color_discrete_map={"failed": "#c44e52", "passed": "#55a868"},
                           title="Predicted probabilities, validation cars")
        fig.add_vline(x=threshold, line_dash="dot")
        st.plotly_chart(fig, use_container_width=True)
st.caption(OGL_NOTE)
