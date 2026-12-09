
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="NOVA CELL AI",
    page_icon="🧬",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("nova_cell_model.joblib")

try:
    model = load_model()
except Exception:
    st.error("Model loading failed. Please check the model file.")
    st.stop()

st.title("🧬 NOVA CELL AI")
st.subheader("Breast Cancer Classification System")

st.write(
    "An AI-based application that classifies "
    "breast cell measurements into two categories."
)

st.caption("Student Project | Eman Mohamed Salem")

if not hasattr(model, "named_steps"):
    st.error("The saved model has an unexpected format.")
    st.stop()

if "standardscaler" not in model.named_steps:
    st.error("StandardScaler was not found in the saved model.")
    st.stop()

scaler = model.named_steps["standardscaler"]
feature_names = list(scaler.feature_names_in_)
default_values = scaler.mean_

with st.sidebar:
    st.header("Project Information")
    st.write("**Project:** NOVA CELL AI")
    st.write("**Student:** Eman Mohamed Salem")
    st.write("**Dataset:** Breast Cancer Wisconsin")
    st.write("**Model:** Logistic Regression")
    st.divider()
    st.write("**Dataset Information**")
    st.write("Records: 569")
    st.write("Input Features: 30")
    st.write("Target: diagnosis")

st.divider()
st.header("Cell Measurements")

st.write(
    "Enter the numerical cell measurements "
    "to get a classification prediction."
)

input_data = {}

with st.form("prediction_form"):
    columns = st.columns(2)

    for i, feature in enumerate(feature_names):
        with columns[i % 2]:
            input_data[feature] = st.number_input(
                label=feature.replace("_", " ").title(),
                min_value=0.0,
                value=float(default_values[i]),
                step=0.01,
                format="%.4f",
                key=f"feature_{i}"
            )

    predict_button = st.form_submit_button(
        "Predict",
        type="primary",
        use_container_width=True
    )

if predict_button:

    invalid_features = [
        feature
        for feature, value in input_data.items()
        if not np.isfinite(value) or value < 0
    ]

    if invalid_features:
        st.error(
            "Invalid Input! Please enter valid "
            "non-negative numerical values."
        )

    else:
        input_df = pd.DataFrame(
            [input_data],
            columns=feature_names
        )

        try:
            prediction = int(model.predict(input_df)[0])
            probabilities = model.predict_proba(input_df)[0]

            class_labels = {
                0: "Benign (Non-Cancerous)",
                1: "Malignant (Cancerous)"
            }

            if prediction not in class_labels:
                st.error("Unexpected prediction class.")
                st.stop()

            result_label = class_labels[prediction]

            st.divider()
            st.subheader("Prediction Result")

            if prediction == 0:
                st.success(
                    f"Classification Result: {result_label}"
                )
            else:
                st.warning(
                    f"Classification Result: {result_label}"
                )

            confidence = float(np.max(probabilities)) * 100

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(confidence / 100)

            probability_data = pd.DataFrame({
                "Class": [
                    class_labels[int(c)]
                    for c in model.classes_
                ],
                "Probability (%)": probabilities * 100
            })

            st.subheader("Prediction Probabilities")

            st.bar_chart(
                probability_data.set_index("Class")
            )

            st.dataframe(
                probability_data,
                hide_index=True,
                use_container_width=True
            )

            st.divider()
            st.subheader("Model Comparison")

            comparison_data = pd.DataFrame({
                "Model": [
                    "Decision Tree",
                    "Logistic Regression"
                ],
                "Accuracy": [
                    "92.98%",
                    "96.49%"
                ]
            })

            st.table(comparison_data)

            st.caption(
                "Logistic Regression achieved the highest "
                "accuracy on the selected test set."
            )

        except Exception:
            st.error(
                "Prediction failed. Please check the input "
                "values and the saved model."
            )

st.divider()

st.info(
    "This application is for educational purposes "
    "and is not a medical diagnostic tool."
)

st.caption(
    "NOVA CELL AI | Breast Cancer Classification Project"
)
