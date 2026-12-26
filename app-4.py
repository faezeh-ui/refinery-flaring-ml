import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from features import (FEATURE_COLS, RAW_COLS, ROLL_WINDOW, SAMPLE_MINUTES,
                      add_features, make_live_row, out_of_range)

BASE = Path(__file__).parent
st.set_page_config(page_title="Flaring Prediction", layout="wide")

# گروه‌بندی ویژگی‌ها برای توضیح پیش‌بینی (هر گروه = یک «عامل» قابل‌فهم)
FEATURE_GROUPS = {
    "Temperature (level & trend)": ["Temperature", "Temp_Roll", "Temp_Delta"],
    "Pressure (level & trend)": ["Pressure", "Pres_Roll", "Pressure_Delta"],
    "Pressure/Temperature ratio": ["P_T_Ratio"],
    "Flow rate": ["Flow_Rate"],
    "Load": ["Load"],
    "Hour of day": ["Hour"],
}


# ── بارگذاری فایل‌های ذخیره‌شده از نوت‌بوک ──────────────────────────
@st.cache_resource
def load_pipeline():
    return joblib.load(BASE / "full_pipeline.pkl")


@st.cache_data
def load_meta():
    return json.loads((BASE / "model_meta.json").read_text(encoding="utf-8"))


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "refinery_data.csv", parse_dates=["Timestamp"])


@st.cache_data
def prepare():
    """ویژگی‌ها و احتمال مدل برای کل داده + مقدار «نرمالِ معمول» هر ویژگی."""
    feats = add_features(load_data())
    probs = load_pipeline().predict_proba(feats[FEATURE_COLS])[:, 1]
    baseline = feats.loc[feats["Is_Flaring"] == 0, FEATURE_COLS].median()
    return feats, probs, baseline


def group_contributions(pipe, row, baseline):
    """هر گروه از ویژگی‌ها را با مقدار نرمالِ معمول عوض می‌کند و می‌بیند احتمال
    چقدر تغییر می‌کند. مثبت = آن گروه احتمال فلرینگ را بالا برده. (تقریبی)"""
    row = row[FEATURE_COLS]
    p = float(pipe.predict_proba(row)[0, 1])
    out = {}
    for name, cols in FEATURE_GROUPS.items():
        alt = row.copy()
        for c in cols:
            alt[c] = baseline[c]
        out[name] = p - float(pipe.predict_proba(alt)[0, 1])
    return p, pd.Series(out).sort_values()


def plot_contributions(contrib):
    fig, ax = plt.subplots(figsize=(6, 3))
    vals = contrib * 100
    ax.barh(vals.index, vals.values,
            color=["tomato" if v > 0 else "steelblue" for v in vals.values])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Effect on flaring probability (percentage points)")
    plt.tight_layout()
    return fig


needed = ["full_pipeline.pkl", "model_meta.json", "refinery_data.csv"]
missing = [f for f in needed if not (BASE / f).exists()]
if missing:
    st.error(f"Missing files next to app.py: {', '.join(missing)}. "
             "Run the notebook first and copy them here.")
    st.stop()

pipe = load_pipeline()
meta = load_meta()
data = load_data()
feats, all_probs, baseline = prepare()
thr = meta["threshold"]
high = max(0.5, thr)
horizon = meta["horizon_minutes"]

with st.sidebar:
    st.markdown("### About")
    st.write("Random Forest model predicting flaring events in refinery processes.")
    st.caption("Synthetic data — proof of concept only.")

st.title("Refinery Flaring Prediction")
st.caption(meta["data_note"])

tab1, tab2, tab3, tab4 = st.tabs(
    ["Dashboard", "Model Performance", "Manual Prediction", "Live Monitor"])

# ── Tab 1: Dashboard ───────────────────────────────────────────────
with tab1:
    st.subheader("Dataset overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Samples", f"{len(data):,}")
    c2.metric("Flaring rate", f"{data['Is_Flaring'].mean() * 100:.1f}%")
    c3.metric("Period", f"{data['Timestamp'].min():%Y-%m-%d} → {data['Timestamp'].max():%Y-%m-%d}")

    n_show = st.slider("Last N samples to plot", 100, len(data), min(500, len(data)), 50)
    d = data.tail(n_show)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(d["Timestamp"], d["Temperature"], color="steelblue", linewidth=0.8)
    axes[0].set_ylabel("Temperature")
    axes[1].plot(d["Timestamp"], d["Pressure"], color="tomato", linewidth=0.8)
    f = d[d["Is_Flaring"] == 1]
    axes[1].scatter(f["Timestamp"], f["Pressure"], color="red", s=8, label="Flaring", zorder=5)
    axes[1].set_ylabel("Pressure")
    axes[1].legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ── Tab 2: Model Performance ───────────────────────────────────────
with tab2:
    m = meta["metrics"]
    st.subheader(f"Random Forest — predicts flaring within the next {horizon} min")
    cols = st.columns(5)
    cols[0].metric("AUC", f"{m['auc']:.3f}")
    cols[1].metric("PR-AUC", f"{m['pr_auc']:.3f}")
    cols[2].metric("F1", f"{m['f1']:.3f}")
    cols[3].metric("Precision", f"{m['precision']:.3f}")
    cols[4].metric("Recall", f"{m['recall']:.3f}")
    st.caption(f"Decision threshold {thr:.2f} (chosen on validation data). "
               f"Time-series CV F1: {m['ts_cv_f1_mean']:.3f} ± {m['ts_cv_f1_std']:.3f}. "
               f"Test set: {meta['n_test']} samples, last part of the timeline.")

    col1, col2 = st.columns(2)
    with col1:
        cm = np.array(meta["confusion_matrix"])
        fig1, ax1 = plt.subplots(figsize=(5, 4))
        ax1.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax1.text(j, i, int(v), ha="center", va="center",
                     color="white" if v > cm.max() / 2 else "black")
        ax1.set_xticks([0, 1], ["Normal", "Flaring"])
        ax1.set_yticks([0, 1], ["Normal", "Flaring"])
        ax1.set_xlabel("Predicted")
        ax1.set_ylabel("Actual")
        ax1.set_title("Confusion Matrix (Test)")
        st.pyplot(fig1)
        plt.close(fig1)
    with col2:
        imp = pd.Series(meta["feature_importance"]).sort_values()
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        imp.plot(kind="barh", ax=ax2, color="steelblue")
        ax2.set_title("Feature Importance")
        st.pyplot(fig2)
        plt.close(fig2)

# ── Tab 3: Manual Prediction (+ توضیح پیش‌بینی) ────────────────────
with tab3:
    st.subheader("Manual prediction — last 4 readings")
    st.write(f"The model uses rolling averages and changes over the last {ROLL_WINDOW} "
             f"readings, so enter {ROLL_WINDOW} consecutive readings "
             f"({SAMPLE_MINUTES} min apart, oldest first).")

    default = data[RAW_COLS].tail(ROLL_WINDOW).round(1).reset_index(drop=True)
    edited = st.data_editor(
        default,
        num_rows="fixed",
        column_config={c: st.column_config.NumberColumn(c, step=0.5, format="%.1f")
                       for c in RAW_COLS},
    )

    last_ts = data["Timestamp"].iloc[-1]
    d_in = st.date_input("Date of the last reading", last_ts.date())
    t_in = st.time_input("Time of the last reading", last_ts.time())

    if edited[RAW_COLS].isnull().any().any():
        st.info("Fill in all values to see the prediction.")
    else:
        for msg in out_of_range(edited, meta["train_ranges"]):
            st.warning(f"Outside the training range — prediction may be unreliable. {msg}")

        row = make_live_row(edited, pd.Timestamp.combine(d_in, t_in))
        prob, contrib = group_contributions(pipe, row, baseline)

        st.divider()
        txt = f"Flaring probability in the next {horizon} min: {prob * 100:.1f}%"
        if prob >= high:
            st.error(f"HIGH RISK — {txt}")
        elif prob >= thr:
            st.warning(f"ALERT (above decision threshold {thr:.2f}) — {txt}")
        else:
            st.success(f"NORMAL — {txt}")
        st.progress(prob, text=txt)

        st.markdown("#### Why this prediction?")
        fig3 = plot_contributions(contrib)
        st.pyplot(fig3)
        plt.close(fig3)
        st.caption("Red bars push the probability up, blue bars push it down, compared with a "
                   "typical normal reading. This is an approximation: each bar replaces one group "
                   "of features with typical normal values, so the bars do not add up exactly.")

        with st.expander("Features sent to the model"):
            st.dataframe(row.T.rename(columns={row.index[0]: "value"}))

# ── Tab 4: Live Monitor (بازپخش داده‌ی تست مثل جریان سنسور) ────────
n_sim = min(meta["n_test"], len(feats))
sim = feats.tail(n_sim).reset_index(drop=True)
sim_prob = all_probs[-n_sim:]

if "pos" not in st.session_state:
    st.session_state["pos"] = 0


def render_frame(i, box):
    lo = max(0, i - 59)
    win = sim.iloc[lo:i + 1]
    prob = float(sim_prob[i])
    actual = int(sim["Is_Flaring"].iloc[i])
    with box.container():
        if prob >= thr:
            p, contrib = group_contributions(pipe, sim.iloc[[i]], baseline)
            driver, effect = contrib.idxmax(), contrib.max()
            why = f" Main driver: {driver} (+{effect * 100:.0f} pp)." if effect > 0.01 else ""
        else:
            why = ""
        msg = f"{sim['Timestamp'].iloc[i]:%Y-%m-%d %H:%M} — flaring probability {prob * 100:.1f}%.{why}"
        if prob >= high:
            st.error("HIGH RISK — " + msg)
        elif prob >= thr:
            st.warning("ALERT — " + msg)
        else:
            st.success("NORMAL — " + msg)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Row", f"{i + 1} / {n_sim}")
        m2.metric("Alerts so far", int((sim_prob[:i + 1] >= thr).sum()))
        m3.metric("Actual flaring rows so far", int(sim["Is_Flaring"].iloc[:i + 1].sum()))
        m4.metric("Actual state now", "FLARING" if actual else "normal")

        chart = pd.DataFrame({"Flaring probability": sim_prob[lo:i + 1],
                              "Alert threshold": thr},
                             index=win["Timestamp"])
        st.line_chart(chart)
        st.line_chart(win.set_index("Timestamp")[["Temperature"]])
        st.line_chart(win.set_index("Timestamp")[["Pressure"]])


with tab4:
    st.subheader("Live monitor — replay of the held-out test period")
    st.write("Rows arrive one by one like sensor data, and the model scores each new row. "
             "This period was not used for training. "
             "Press Pause (or touch any control) to stop the replay.")

    b1, b2, b3, b4 = st.columns([1, 1, 1, 2])
    start = b1.button("Start / Resume")
    pause = b2.button("Pause")
    reset = b3.button("Reset")
    speed = b4.slider("Speed (rows per second)", 1, 10, 4)

    if reset:
        st.session_state["pos"] = 0
    box = st.empty()

    if start:
        if st.session_state["pos"] >= n_sim - 1:
            st.session_state["pos"] = 0
        for i in range(st.session_state["pos"], n_sim):
            st.session_state["pos"] = i
            render_frame(i, box)
            time.sleep(1.0 / speed)
        st.caption("Replay finished — press Reset to run it again.")
    elif st.session_state["pos"] > 0:
        render_frame(st.session_state["pos"], box)
        st.caption("Paused. Press Start / Resume to continue.")
    else:
        st.info("Press Start / Resume to begin the replay.")
