import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ============================================================
# Predictive Maintenance Dashboard
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "predictive_maintenance_model.pkl"

# Approximate observed ranges in the AI4I 2020 dataset.
# These are dataset reference ranges, NOT safe operating limits.
REFERENCE_RANGES = {
    "Air temperature [K]": (295.3, 304.5),
    "Process temperature [K]": (305.7, 313.8),
    "Rotational speed [rpm]": (1168, 2886),
    "Torque [Nm]": (3.8, 76.6),
    "Tool wear [min]": (0, 253),
}

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="wide",
)

# --------------------------- Styling ---------------------------

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0b1220 0%, #111827 55%, #172033 100%);
        color: #f3f4f6;
    }
    [data-testid="stSidebar"] {
        background-color: #0f172a;
    }
    .main-title {
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        margin-bottom: 0.15rem;
        color: #f8fafc;
    }
    .subtitle {
        color: #b8c4d6;
        font-size: 1.02rem;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background: rgba(30, 41, 59, 0.92);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 14px;
        padding: 18px 20px;
        min-height: 110px;
    }
    .metric-label {
        color: #b8c4d6;
        font-size: 0.9rem;
        margin-bottom: 8px;
    }
    .metric-value {
        color: #f8fafc;
        font-size: 1.8rem;
        font-weight: 750;
    }
    .section-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 0.4rem;
        margin-bottom: 0.7rem;
    }
    .small-note {
        color: #cbd5e1;
        font-size: 0.86rem;
    }
    /* Make the prediction button prominent and easy to find. */
    [data-testid="stSidebar"] button[kind="primary"] {
        background: linear-gradient(90deg, #2563eb, #7c3aed) !important;
        color: #ffffff !important;
        border: 0 !important;
        border-radius: 10px !important;
        min-height: 3rem !important;
        font-weight: 700 !important;
        width: 100% !important;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.28);
    }
    [data-testid="stSidebar"] button[kind="primary"]:hover {
        background: linear-gradient(90deg, #1d4ed8, #6d28d9) !important;
        border: 0 !important;
    }
    [data-testid="stSidebar"] [data-testid="stNumberInput"],
    [data-testid="stSidebar"] [data-testid="stSelectbox"] {
        margin-bottom: 0.7rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------- Model loading ---------------------------

@st.cache_resource
def load_model(model_path):
    """Load the trained model from the project's models directory."""
    return joblib.load(model_path)


model = None
model_error = None

try:
    if MODEL_PATH.exists():
        model = load_model(MODEL_PATH)
    else:
        model_error = f"Model file not found: {MODEL_PATH}"
except Exception as exc:
    model_error = str(exc)

# --------------------------- Sidebar inputs ---------------------------

st.sidebar.title("⚙️ Machine Sensor Inputs")
st.sidebar.caption("Enter the latest sensor measurements.")

machine_type = st.sidebar.selectbox(
    "Machine type",
    options=["L", "M", "H"],
    index=1,
    help="Machine category used by the AI4I dataset: L, M, or H.",
)

air_temp = st.sidebar.number_input(
    "Air temperature (K)",
    min_value=280.0,
    max_value=310.0,
    value=300.0,
    step=0.1,
)
process_temp = st.sidebar.number_input(
    "Process temperature (K)",
    min_value=280.0,
    max_value=320.0,
    value=307.0,
    step=0.1,
)
rotational_speed = st.sidebar.number_input(
    "Rotational speed (rpm)",
    min_value=500,
    max_value=3000,
    value=1200,
    step=10,
)
torque = st.sidebar.number_input(
    "Torque (Nm)",
    min_value=1.0,
    max_value=100.0,
    value=60.0,
    step=0.5,
)
tool_wear = st.sidebar.number_input(
    "Tool wear (min)",
    min_value=0,
    max_value=300,
    value=220,
    step=1,
)

st.sidebar.markdown("<div style='height: 0.5rem'></div>", unsafe_allow_html=True)
submitted = st.sidebar.button(
    "🔍  Predict machine condition",
    type="primary",
    width="stretch",
)

# --------------------------- Main dashboard ---------------------------

st.markdown(
    '<div class="main-title">Predictive Maintenance Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Machine health monitoring and failure-risk estimation using machine learning.</div>',
    unsafe_allow_html=True,
)

metric_col1, metric_col2, metric_col3 = st.columns(3)

with metric_col1:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">AI Model</div>'
        '<div class="metric-value">Random Forest</div></div>',
        unsafe_allow_html=True,
    )

with metric_col2:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">Test Accuracy</div>'
        '<div class="metric-value">97.95%</div></div>',
        unsafe_allow_html=True,
    )

with metric_col3:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">Input Sensors</div>'
        '<div class="metric-value">5 + Type</div></div>',
        unsafe_allow_html=True,
    )

st.caption(
    "Accuracy is from the project's held-out test set. Because failures are uncommon "
    "in the dataset, accuracy alone does not describe failure-detection performance."
)
st.divider()

if model is None:
    st.error("The trained model could not be loaded.")
    st.code(model_error or "Unknown model-loading error")
    st.info(
        "Check that models/predictive_maintenance_model.pkl exists and "
        "that the project's Python environment is active."
    )
    st.stop()

# --------------------------- Sensor summary ---------------------------

st.markdown('<div class="section-title">Current Sensor Measurements</div>', unsafe_allow_html=True)

sensor_data = pd.DataFrame(
    [
        {"Measurement": "Machine type", "Value": machine_type, "Unit": "Category"},
        {"Measurement": "Air temperature", "Value": air_temp, "Unit": "K"},
        {"Measurement": "Process temperature", "Value": process_temp, "Unit": "K"},
        {"Measurement": "Rotational speed", "Value": rotational_speed, "Unit": "rpm"},
        {"Measurement": "Torque", "Value": torque, "Unit": "Nm"},
        {"Measurement": "Tool wear", "Value": tool_wear, "Unit": "min"},
    ]
)

left_col, right_col = st.columns([1.05, 1])

with left_col:
    st.markdown('<div class="section-title">Sensor Overview</div>', unsafe_allow_html=True)
    chart_data = pd.DataFrame(
        {
            "Sensor": ["Air temp (K)", "Process temp (K)", "Speed (rpm)", "Torque (Nm)", "Tool wear (min)"],
            "Value": [air_temp, process_temp, rotational_speed, torque, tool_wear],
        }
    ).set_index("Sensor")
    st.bar_chart(chart_data, width="stretch")
    st.markdown(
        '<div class="small-note">The chart compares raw sensor values with different units; '
        'use the table for the exact readings.</div>',
        unsafe_allow_html=True,
    )

with right_col:
    st.markdown('<div class="section-title">Measurements and Dataset Reference Ranges</div>', unsafe_allow_html=True)

    table_rows = []
    values_by_name = {
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
    }

    for name, value in values_by_name.items():
        lower, upper = REFERENCE_RANGES[name]
        table_rows.append(
            {
                "Measurement": name,
                "Current value": value,
                "Dataset reference range": f"{lower:g}–{upper:g}",
            }
        )

    reference_df = pd.DataFrame(table_rows)
    st.dataframe(reference_df, width="stretch", hide_index=True)

    st.caption(
        "Ranges are approximate observed values in the AI4I 2020 dataset, not machine "
        "safety thresholds or engineering specifications."
    )

st.divider()

# --------------------------- Prediction ---------------------------

st.markdown('<div class="section-title">Machine Failure Prediction</div>', unsafe_allow_html=True)

input_data = pd.DataFrame(
    [
        {
            "Type": machine_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
        }
    ]
)

if submitted:
    try:
        prediction = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]
        classes = list(model.classes_)
        failure_index = classes.index(1)
        failure_probability = float(probabilities[failure_index])

        result_col, probability_col = st.columns([1, 1])

        with result_col:
            if prediction == 1:
                st.error("⚠️ The model predicts a possible machine failure.")
                st.write("Recommendation: inspect the machine and review the sensor readings.")
            else:
                st.success("✅ The model does not predict a failure for these inputs.")
                st.write("Recommendation: continue routine monitoring and maintenance checks.")

        with probability_col:
            st.metric("Estimated failure probability", f"{failure_probability:.1%}")
            st.progress(max(0.0, min(1.0, failure_probability)))
            st.caption(
                "This is the model's estimated probability for the supplied inputs, "
                "not a guarantee that a failure will or will not occur."
            )

        outside_ranges = [
            name
            for name, value in values_by_name.items()
            if not (REFERENCE_RANGES[name][0] <= value <= REFERENCE_RANGES[name][1])
        ]
        if outside_ranges:
            st.warning(
                "One or more readings are outside the approximate dataset reference ranges: "
                + ", ".join(outside_ranges)
                + ". Predictions for unusual or out-of-distribution inputs may be unreliable."
            )

    except Exception as exc:
        st.error("Prediction failed. Check that the saved model matches the input feature names.")
        st.exception(exc)
else:
    st.info("Enter the sensor values in the sidebar and select **Predict machine condition** to run a prediction.")



