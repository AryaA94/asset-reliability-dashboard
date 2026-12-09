"""Asset Reliability Dashboard (Streamlit).

Run locally:  streamlit run streamlit_app.py
All data is SIMULATED (NASA C-MAPSS FD001). Costs are user assumptions.
"""

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from asset_reliability import excel_report  # noqa: E402
from asset_reliability import maintenance as mt  # noqa: E402
from asset_reliability import pipeline  # noqa: E402
from asset_reliability import reliability as rel  # noqa: E402
from asset_reliability.rul import RUL_CAP  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#666666"

st.set_page_config(page_title="Asset Reliability Dashboard", layout="wide")


@st.cache_resource(show_spinner="Downloading data and training the model (first run only)...")
def load():
    return pipeline.build()


@st.cache_data(show_spinner="Running 1,000 bootstrap refits...")
def bootstrap_ci(times: tuple) -> dict:
    return rel.bootstrap_weibull(np.array(times), n_boot=1000, seed=42)


fm = load()
w = fm.weibull

st.title("Asset Reliability Dashboard")
st.caption(
    "**Simulated data:** NASA C-MAPSS FD001 turbofan engines (100 run-to-failure training engines, "
    "100 test engines stopped before failure). Not real plant or fleet data. Costs are assumptions you set."
)

fleet_tab, unit_tab, weibull_tab, cost_tab = st.tabs(["Fleet", "Engine detail", "Weibull", "Cost optimiser"])

# ---------------- Fleet ----------------
with fleet_tab:
    threshold = st.slider("Risk threshold: flag engines with predicted RUL at or below (cycles)", 5, 60, 30)
    table = pipeline.fleet_table(fm, threshold)
    counts = table.risk.value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Engines in test fleet", len(table))
    c2.metric("High risk", int(counts.get("High", 0)), help=f"Predicted RUL <= {threshold}")
    c3.metric("Watch", int(counts.get("Watch", 0)), help=f"Predicted RUL <= {2 * threshold}")
    c4.metric("Median predicted RUL", f"{table.predicted_rul.median():.0f} cycles")

    icons = {"High": "🔴 High", "Watch": "🟠 Watch", "OK": "🟢 OK"}
    show = table.assign(risk=table.risk.map(icons))[
        ["unit", "risk", "predicted_rul", "health_index", "last_cycle", "true_rul", "error"]]
    st.dataframe(
        show, hide_index=True, use_container_width=True,
        column_config={
            "unit": "Unit",
            "risk": "Risk",
            "predicted_rul": st.column_config.NumberColumn("Predicted RUL", format="%.0f"),
            "health_index": st.column_config.ProgressColumn("Health index", min_value=0, max_value=1, format="%.2f"),
            "last_cycle": "Age (cycles)",
            "true_rul": st.column_config.NumberColumn("True RUL*", help="Known only because the data is simulated"),
            "error": st.column_config.NumberColumn("Pred - true", format="%.0f"),
        },
    )
    st.caption(f"Model: gradient boosting trained on RUL capped at {RUL_CAP} cycles, so predictions never exceed "
               f"{RUL_CAP}. *True RUL comes from NASA's answer file; a real fleet would not have it.")
    st.download_button(
        "Download Excel report (.xlsx)",
        data=excel_report.build_workbook(fm, threshold, st.session_state.get("cp", 1.0),
                                         st.session_state.get("cf", 5.0)),
        file_name="fleet_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        help="Fleet table, Weibull and cost sheets with Excel charts. Uses the cost sliders' current values.",
    )

# ---------------- Engine detail ----------------
with unit_tab:
    units = fm.predictions.sort_values("unit")
    unit = st.selectbox("Test engine (unit number)", units.unit.tolist(),
                        index=int(units.predicted_rul.values.argmin()))
    eid = int(units.loc[units.unit == unit, "engine_id"].iloc[0])
    hist = fm.engine_history(eid)
    last = hist.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted RUL now", f"{last.predicted_rul:.0f} cycles")
    c2.metric("True RUL (simulation answer)", f"{last.true_rul:.0f} cycles")
    c3.metric("Health index now", f"{last.health_index:.2f}")

    left, right = st.columns(2)
    with left:
        rul_long = hist.melt("cycle", ["predicted_rul", "true_rul"], var_name="series", value_name="RUL")
        rul_long["series"] = rul_long.series.map({"predicted_rul": "Predicted", "true_rul": "True"})
        chart = alt.Chart(rul_long, title="Remaining useful life over this engine's history").mark_line(
            strokeWidth=2).encode(
            x=alt.X("cycle:Q", title="Cycle"),
            y=alt.Y("RUL:Q", title="RUL (cycles)"),
            color=alt.Color("series:N", scale=alt.Scale(domain=["Predicted", "True"], range=[BLUE, ORANGE]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["series", "cycle", alt.Tooltip("RUL:Q", format=".0f")],
        )
        st.altair_chart(chart, use_container_width=True)
    with right:
        hi = alt.Chart(hist, title="Health index (1 = new, 0 = failed)").mark_line(
            color=AQUA, strokeWidth=2).encode(
            x=alt.X("cycle:Q", title="Cycle"),
            y=alt.Y("health_index:Q", title="Health index", scale=alt.Scale(domain=[0, 1])),
            tooltip=["cycle", alt.Tooltip("health_index:Q", format=".2f")],
        )
        st.altair_chart(hi, use_container_width=True)

    sensor = st.selectbox("Sensor trend (smoothed, trailing 5-cycle mean)", fm.sensors,
                          index=fm.sensors.index("s11") if "s11" in fm.sensors else 0)
    sc = alt.Chart(hist, title=f"Sensor {sensor}").mark_line(color=BLUE, strokeWidth=2).encode(
        x=alt.X("cycle:Q", title="Cycle"),
        y=alt.Y(f"{sensor}:Q", title=sensor, scale=alt.Scale(zero=False)),
        tooltip=["cycle", alt.Tooltip(f"{sensor}:Q", format=".3f")],
    )
    st.altair_chart(sc, use_container_width=True)

# ---------------- Weibull ----------------
with weibull_tab:
    train_t = fm.lifetimes[fm.lifetimes.split == "train"].last_cycle.to_numpy()
    ci = bootstrap_ci(tuple(train_t.tolist()))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Shape beta", f"{w.beta:.2f}", help=f"95% bootstrap CI {ci['beta'][0]:.2f} to {ci['beta'][1]:.2f}")
    c2.metric("Scale eta", f"{w.eta:.0f} cycles", help=f"95% CI {ci['eta'][0]:.0f} to {ci['eta'][1]:.0f}")
    c3.metric("B10 life", f"{w.b10:.0f} cycles", help=f"95% CI {ci['b10'][0]:.0f} to {ci['b10'][1]:.0f}")
    c4.metric("Mean life (MTTF)", f"{w.mttf:.0f} cycles", help=f"95% CI {ci['mttf'][0]:.0f} to {ci['mttf'][1]:.0f}")
    st.markdown(
        f"**What beta = {w.beta:.2f} means:** beta below 1 means early failures, near 1 means random failures, "
        "above 1 means wear-out. Here the failure rate rises with age, so replacing engines before they get "
        "old can pay off. B10 is the age by which 10% of engines are expected to have failed."
    )
    lt = fm.lifetimes
    t_all = lt.last_cycle.to_numpy(float)
    event = (lt.split == "train").to_numpy()
    km_t, km_s = rel.kaplan_meier(t_all, event)
    grid = np.linspace(1, 400, 300)
    curves = pd.concat([
        pd.DataFrame({"age": grid, "R": w.reliability(grid), "curve": "Weibull fit (train failures)"}),
        pd.DataFrame({"age": np.r_[0, km_t], "R": np.r_[1, km_s],
                      "curve": "Kaplan-Meier (train + censored test)"}),
    ])
    left, right = st.columns(2)
    with left:
        names = ["Weibull fit (train failures)", "Kaplan-Meier (train + censored test)"]
        color = alt.Color("curve:N", scale=alt.Scale(domain=names, range=[BLUE, ORANGE]),
                          legend=alt.Legend(title=None, orient="top", labelLimit=400))
        enc = dict(x=alt.X("age:Q", title="Age (cycles)"),
                   y=alt.Y("R:Q", title="Probability of surviving past t"), color=color,
                   tooltip=["curve", alt.Tooltip("age:Q", format=".0f"), alt.Tooltip("R:Q", format=".3f")])
        rc = (alt.Chart(curves[curves.curve == names[0]], title="Reliability R(t)").mark_line(strokeWidth=2).encode(**enc)
              + alt.Chart(curves[curves.curve == names[1]]).mark_line(strokeWidth=2, interpolate="step-after").encode(**enc))
        st.altair_chart(rc, use_container_width=True)
    with right:
        hz = pd.DataFrame({"age": grid, "hazard": w.hazard(grid)})
        hc = alt.Chart(hz, title="Hazard rate h(t)").mark_line(color=BLUE, strokeWidth=2).encode(
            x=alt.X("age:Q", title="Age (cycles)"),
            y=alt.Y("hazard:Q", title="Failures per cycle, given survival"),
            tooltip=[alt.Tooltip("age:Q", format=".0f"), alt.Tooltip("hazard:Q", format=".4f")],
        )
        st.altair_chart(hc, use_container_width=True)

# ---------------- Cost optimiser ----------------
with cost_tab:
    st.markdown("Replace each engine at a planned age **T**, or when it fails, whichever comes first. "
                "**The costs below are assumptions in relative units, not real prices.**")
    c1, c2 = st.columns(2)
    cp = c1.slider("Preventive replacement cost Cp", 0.5, 10.0, 1.0, 0.5, key="cp")
    cf = c2.slider("Failure replacement cost Cf", 0.5, 100.0, 5.0, 0.5, key="cf")
    opt = mt.optimal_age(w.beta, w.eta, cp, cf)
    m1, m2, m3 = st.columns(3)
    if opt.age is None:
        m1.metric("Optimal replacement age", "Run to failure")
    else:
        m1.metric("Optimal replacement age", f"{opt.age:.0f} cycles")
    m2.metric("Cost per cycle", f"{opt.cost_rate:.4f}")
    m3.metric("Saving vs run-to-failure", f"{100 * opt.saving_vs_run_to_failure:.1f}%")
    curve = pipeline.cost_curve(w, cp, cf)
    line = alt.Chart(curve, title=f"Expected cost per cycle (Cf/Cp = {cf / cp:.1f})").mark_line(
        color=BLUE, strokeWidth=2).encode(
        x=alt.X("age:Q", title="Planned replacement age T (cycles)"),
        y=alt.Y("cost_per_cycle:Q", title="Expected cost per cycle"),
        tooltip=[alt.Tooltip("age:Q", format=".0f"), alt.Tooltip("cost_per_cycle:Q", format=".5f")],
    )
    rtf = alt.Chart(pd.DataFrame({"y": [opt.run_to_failure_cost_rate]})).mark_rule(
        color=GRAY, strokeDash=[4, 4]).encode(y="y:Q")
    layers = line + rtf
    if opt.age is not None:
        layers += alt.Chart(pd.DataFrame({"age": [opt.age], "c": [opt.cost_rate]})).mark_point(
            color=ORANGE, size=90, filled=True).encode(x="age:Q", y="c:Q")
    st.altair_chart(layers, use_container_width=True)
    st.caption("Dashed line: cost per cycle if engines always run to failure (Cf / mean life). "
               "Model assumes a replaced engine is as good as new and the Weibull fit is correct.")
