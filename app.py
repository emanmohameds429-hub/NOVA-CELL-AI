
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="NOVA CELL AI",
    page_icon="🧬",
    layout="wide"
)

model = joblib.load("nova_cell_model.joblib")

st.title("🧬 NOVA CELL AI")
st.subheader("Breast Cancer Classification System")

st.write(
    "An AI-based educational system for breast cancer classification."
)

st.caption("Student Project | Educational AI Application")

scaler = model.named_steps["standardscaler"]
feature_names = scaler.feature_names_in_
default_values = scaler.mean_

st.divider()
st.header("Cell Measurements")

input_data = {}

with st.form("prediction_form"):
    columns = st.columns(2)

    for i, feature in enumerate(feature_names):
        with columns[i % 2]:
            input_data[feature] = st.number_input(
                feature,
                min_value=0.0,
                value=float(default_values[i]),
                format="%.4f"
            )

    predict_button = st.form_submit_button("Predict")

if predict_button:
    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 0:
        result_label = "Benign (Non-Cancerous)"
    else:
        result_label = "Malignant (Cancerous)"

    st.success(
        f"Classification Result: {result_label}"
    )

    confidence = max(probabilities) * 100

    st.metric(
        "Prediction Confidence",
        f"{confidence:.2f}%"
    )

    probability_data = pd.DataFrame({
        "Class": [
            "Benign" if c == 0 else "Malignant"
            for c in model.classes_
        ],
        "Probability": probabilities * 100
    })

    st.subheader("Prediction Probabilities")

    st.bar_chart(
        probability_data.set_index("Class")
    )

    st.subheader("Model Comparison")

    comparison_data = pd.DataFrame({
        "Model": ["Decision Tree", "Logistic Regression"],
        "Accuracy": ["92.98%", "96.49%"]
    })

    st.dataframe(comparison_data, hide_index=True)

    st.caption(
        "Logistic Regression achieved the highest accuracy "
        "on the selected test set."
    )

    st.info(
        "This application is an educational AI project "
        "and is not a medical diagnostic tool."
    )

st.divider()
st.caption("NOVA CELL AI | Breast Cancer Classification Project")
