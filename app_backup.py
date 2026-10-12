
    
  
    st.markdown(
        '<div class="metric-card"><div class="metric-label">Input Sensors</div>'
        '<div class="metric-value">5 + Type</div></div>', unsafe_allow_html=True,
    )
st.caption(
    "Accuracy is from the project's held-out test set. Because failures are uncommon "
    "in the dataset, accuracy alone does not describe failure-detection performance."
)
st.divider()

if model is None:
    st.error("The trained model could not be loaded.")
    st.code(model_error or "Unknown model-loading error")
    st.info("Check that models/predictive_maintenance_model.pkl exists and that the project environment is active.")
    st.stop()

# =========================================================
# 6. SENSOR OVERVIEW
# =========================================================
left_col, right_col = st.columns([1.05, 1])
with left_col:
    st.subheader("🌡️ Temperature Overview")
    temperature_chart = pd.DataFrame(
        {"Temperature (K)": [air_temperature, process_temperature]},
        index=["Air Temperature", "Process Temperature"],
    )
    st.bar_chart(temperature_chart, use_container_width=True)
with right_col:
    st.subheader("⚙️ Current Mechanical Readings")
    mechanical_table = pd.DataFrame([
        {"Parameter": "Rotational speed", "Reading": rotational_speed, "Unit": "RPM"},
        {"Parameter": "Torque", "Reading": torque, "Unit": "Nm"},
        {"Parameter": "Tool wear", "Reading": tool_wear, "Unit": "minutes"},
    ])
    st.dataframe(mechanical_table, use_container_width=True, hide_index=True)

st.divider()

# =========================================================
# 7. PREDICTION CENTER
# =========================================================
st.subheader("🤖 AI Prediction Center")
st.write("Analyze the selected operating conditions using the trained model.")

if predict_button:
    input_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
    }])

    try:
        prediction = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]
        failure_index = list(model.classes_).index(1)
        failure_probability = float(probabilities[failure_index])
    except Exception as exc:
        st.error("Prediction failed. Check that the input columns match the model's training features.")
        st.exception(exc)
        st.stop()

    result_col, probability_col = st.columns([1.25, 1])
    with result_col:
        if prediction == 1:
            st.error("🚨 POTENTIAL FAILURE DETECTED")
            st.write("The model predicts a possible machine failure for the supplied operating conditions.")
            st.markdown("**Suggested action:** Inspect the machine and follow the site's maintenance and safety procedures.")
        else:
            st.success("✅ NO FAILURE PREDICTED")
            st.write("The model does not predict a failure for the supplied operating conditions. This does not guarantee that the machine is safe.")
            st.markdown("**Suggested action:** Continue monitoring and follow the established maintenance schedule.")

    with probability_col:
        st.subheader("Failure Probability")
        st.caption("Model-estimated probability")
        st.markdown(
            f"<div style='font-size:2.2rem;font-weight:700;color:#E2E8F0;'>{failure_probability * 100:.2f}%</div>",
            unsafe_allow_html=True,
        )
        st.progress(max(0.0, min(1.0, failure_probability)))
        st.caption("This is a model estimate, not a guarantee of actual machine failure.")

    with st.expander("📋 View Measurements & Dataset Reference Ranges", expanded=True):
        rows = []
        for parameter, details in REFERENCE_RANGES.items():
            value = float(input_data.iloc[0][parameter])
            in_range = details["min"] <= value <= details["max"]
            rows.append({
                "Parameter": parameter,
                "Current Reading": value,
                "Dataset Reference Range": details["range"],
                "Unit": details["unit"],
                "Range Status": "Within dataset range" if in_range else "Outside dataset range",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            "Reference ranges are approximate observed values in the AI4I 2020 dataset. "
            "They are not certified safe operating limits or standalone failure thresholds."
        )
else:
    st.info("Configure the machine measurements in the sidebar, then select **ANALYZE MACHINE** to generate a prediction.")

# =========================================================
# 8. FOOTER
# =========================================================
st.divider()
st.markdown(
    "<div style='text-align:center;color:#64748B;font-size:0.85rem;'>"
    "PREDICTIVE MAINTENANCE SYSTEM<br>"
    "Built with Python · Scikit-learn · Streamlit<br><br>"
    "Decision-support demonstration only. Not connected to live industrial equipment."
    "</div>",
    unsafe_allow_html=True,
)

