import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title  = "SVR Prediction App",
    page_icon   = "🤖",
    layout      = "centered"
)

# ── Load model artifacts ──────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model      = joblib.load("svr_model.pkl")
    scaler_X   = joblib.load("scaler_X.pkl")
    scaler_y   = joblib.load("scaler_y.pkl")
    with open("feature_info.json") as f:
        feature_info = json.load(f)
    with open("target_name.txt") as f:
        target_name = f.read().strip()
    return model, scaler_X, scaler_y, feature_info, target_name

model, scaler_X, scaler_y, feature_info, target_name = load_artifacts()

# ── Header ────────────────────────────────────────────────────
st.title("🤖 SVR Prediction App")
st.markdown(
    f"Enter the feature values below and click **Predict** "
    f"to get the estimated **{target_name}**."
)
st.divider()

# ── Input form ────────────────────────────────────────────────
st.subheader("Input Features")

input_values = {}
cols = st.columns(2)

for i, (feature, info) in enumerate(feature_info.items()):
    col = cols[i % 2]
    with col:
        val = st.number_input(
            label      = feature,
            min_value  = float(info["min"]  - info["std"] * 2),
            max_value  = float(info["max"]  + info["std"] * 2),
            value      = float(info["mean"]),
            step       = float(info["std"] / 10) if info["std"] > 0 else 0.1,
            format     = "%.4f",
            help       = f"Range in training data: {info['min']:.3f} – {info['max']:.3f}"
        )
        input_values[feature] = val

st.divider()

# ── Prediction ────────────────────────────────────────────────
if st.button("Predict", type="primary", use_container_width=True):
    input_df    = pd.DataFrame([input_values])
    input_sc    = scaler_X.transform(input_df)
    pred_scaled = model.predict(input_sc).reshape(-1, 1)
    prediction  = scaler_y.inverse_transform(pred_scaled)[0][0]

    st.success(f"### Predicted {target_name}: `{prediction:.4f}`")

    with st.expander("Show input summary"):
        summary_df = pd.DataFrame({
            "Feature":       list(input_values.keys()),
            "Your Value":    list(input_values.values()),
            "Training Mean": [feature_info[f]["mean"] for f in input_values],
            "Training Min":  [feature_info[f]["min"]  for f in input_values],
            "Training Max":  [feature_info[f]["max"]  for f in input_values],
        })
        st.dataframe(summary_df.set_index("Feature"), use_container_width=True)

# ── Footer ────────────────────────────────────────────────────
st.divider()
st.caption("Powered by SVR (Support Vector Regression) · Built with Streamlit")
