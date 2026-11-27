"""Evaluate: the final model and its rivals on the held-out test set (scored once, notebook E.3)."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from motfail.predict import LABELS
from motfail.ui import OGL_NOTE, get_metrics

st.set_page_config(page_title="Evaluate · MOT failure", page_icon="📊", layout="wide")
st.title("📊 How good is the model?")
m = get_metrics()
test = m["test"]
st.caption(f"{m['model']} on {m['test_rows']:,} test cars that were never used for training or tuning "
           f"(fail rate {m['test_fail_rate']:.1%}). All figures come from notebook section E.")

ci = m["test_ci"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("PR-AUC", f"{ci['pr_auc'][0]:.3f}", help=f"95% CI {ci['pr_auc'][1]:.3f} to {ci['pr_auc'][2]:.3f}. "
          f"A random model scores {m['test_fail_rate']:.3f}.")
c2.metric("ROC-AUC", f"{ci['roc_auc'][0]:.3f}", help=f"95% CI {ci['roc_auc'][1]:.3f} to {ci['roc_auc'][2]:.3f}. "
          "A random model scores 0.5.")
c3.metric("Brier score", f"{ci['brier'][0]:.3f}", help="Mean squared error of the probabilities (lower is better).")
c4.metric("Recall at the chosen threshold", f"{test['tpr']:.1%}",
          help=f"Threshold {m['threshold']} from a 3:1 cost ratio (notebook E.2).")

tab_explore, tab_compare, tab_curves, tab_groups = st.tabs(
    ["Threshold explorer", "Model comparison", "Curves and calibration", "Groups and drivers"])

with tab_explore:
    st.markdown("Move the threshold and watch the trade-off. The confusion matrix is rebuilt from the test "
                "predictions, counted in bins of 0.005.")
    edges = np.array(m["hist"]["edges"])
    fails, passes = np.array(m["hist"]["fail"]), np.array(m["hist"]["pass"])
    left, right = st.columns([1, 1.2])
    with left:
        c = st.slider("Cost ratio c (missed fail : false alarm)", 1.0, 8.0, float(m["cost_ratio"]), 0.5)
        t = st.slider("Threshold", 0.0, 1.0, round(1 / (1 + c) * 200) / 200, 0.005,
                      help="Starts at the cost-optimal 1/(1+c); move it freely.")
        above = edges[:-1] >= t - 1e-9
        tp, fp = int(fails[above].sum()), int(passes[above].sum())
        fn, tn = int(fails.sum()) - tp, int(passes.sum()) - fp
        n = tp + fp + fn + tn
        cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["actually passed", "actually failed"],
                          columns=["predicted pass", "predicted fail"])
        st.dataframe(cm.style.format("{:,}"), use_container_width=True)
    with right:
        recall, precision = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
        fpr = fp / max(fp + tn, 1)
        cost = (c * fn + fp) / n * 1000
        trivial = min(c * (tp + fn), fp + tn) / n * 1000
        k1, k2, k3 = st.columns(3)
        k1.metric("Recall (fails caught)", f"{recall:.1%}")
        k2.metric("Precision (flagged that fail)", f"{precision:.1%}")
        k3.metric("False alarms (of passing cars)", f"{fpr:.1%}")
        k4, k5 = st.columns(2)
        k4.metric("Expected cost per 1,000 cars", f"{cost:,.0f}",
                  delta=f"{cost - trivial:+,.0f} vs the best trivial rule", delta_color="inverse",
                  help="Cost = c × missed fails + false alarms. Trivial rules: flag every car, or none.")
        k5.metric("Cars flagged", f"{(tp + fp) / n:.1%}")

with tab_compare:
    st.markdown(f"Every model was tuned on training data, chosen on validation data, and scored **once** on the "
                f"test set, all at the same threshold ({m['threshold']}).")
    comp = pd.DataFrame(m["comparison"]).set_index("model")
    st.dataframe(comp.style.format("{:.3f}").highlight_max(subset=["PR-AUC", "ROC-AUC", "MCC"], color="#d4edda"),
                 use_container_width=True)
    st.caption("PR-AUC is the main measure (the fail class is 28%). The dummy's high F2 is not a mistake: at this "
               "threshold it flags every car, which F2 rewards. MCC and G-mean expose it (both 0).")
    lift = pd.DataFrame(m["lift"])
    fig = px.bar(lift, x="decile", y="fail_rate", text_auto=".0%",
                 labels={"decile": "risk decile (1 = riskiest tenth of cars)", "fail_rate": "actual fail rate"},
                 title="Lift: actual fail rate by predicted-risk decile")
    fig.add_hline(y=m["test_fail_rate"], line_dash="dot", annotation_text="average")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

with tab_curves:
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Scatter(x=m["roc"]["fpr"], y=m["roc"]["tpr"], name=m["model"]))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="random", line={"dash": "dot", "color": "grey"}))
        fig.update_layout(title=f"ROC curve (AUC {ci['roc_auc'][0]:.3f})", xaxis_title="false-positive rate",
                          yaxis_title="true-positive rate (recall)")
        st.plotly_chart(fig, use_container_width=True)
        fig = go.Figure(go.Scatter(x=m["calibration"]["mean_predicted"], y=m["calibration"]["observed"],
                                   mode="lines+markers", name=m["model"]))
        fig.add_trace(go.Scatter(x=[0, 0.7], y=[0, 0.7], name="perfect", line={"dash": "dot", "color": "grey"}))
        fig.update_layout(title="Calibration: predicted vs actual (10 equal groups)",
                          xaxis_title="mean predicted probability", yaxis_title="actual fail rate")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = go.Figure(go.Scatter(x=m["pr"]["recall"], y=m["pr"]["precision"], name=m["model"]))
        fig.add_hline(y=m["test_fail_rate"], line_dash="dot", annotation_text="random")
        fig.update_layout(title=f"Precision-recall curve (AP {ci['pr_auc'][0]:.3f})", xaxis_title="recall",
                          yaxis_title="precision")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("**Reading the calibration plot:** points on the diagonal mean a predicted 30% really fails "
                    "about 30% of the time. That is why the app can show a probability and set the threshold from "
                    "a cost ratio.")

with tab_groups:
    left, right = st.columns(2)
    with left:
        st.subheader("Errors by car age (threshold 0.25)")
        ages = pd.DataFrame(m["by_age"]).set_index("group")
        order = ["<3", "3–5", "6–8", "9–11", "12–14", "15–19", "20+"]
        ages = ages.reindex([a for a in order if a in ages.index])
        st.dataframe(ages.style.format({"tests": "{:,.0f}", **{c: "{:.3f}" for c in ages.columns if c != "tests"}}),
                     use_container_width=True)
        st.caption("Calibrated in every age band (gap near 0), but one threshold flags few young cars and most old "
                   "ones: a trade-off, not a bug (notebook E.5).")
    with right:
        st.subheader("What the model relies on")
        imp = pd.DataFrame(m["importance"])
        history_drop = imp.loc[imp["feature"].str.startswith("previous-test"), "PR-AUC drop"].iloc[0]
        imp = imp[~imp["feature"].str.contains("together")].head(10)
        imp["feature"] = imp["feature"].map(lambda f: LABELS.get(f, f))
        fig = px.bar(imp.iloc[::-1], x="PR-AUC drop", y="feature", orientation="h",
                     labels={"PR-AUC drop": "drop in PR-AUC when shuffled", "feature": ""})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Permutation importance on validation data (notebook E.4). Correlated features share credit: "
                   f"shuffled together, all previous-test features cost {history_drop:.3f}.")
st.caption(OGL_NOTE)
