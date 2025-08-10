# src/app_streamlit.py
import streamlit as st
import joblib, json
import pandas as pd
from pathlib import Path
import numpy as np

ART = Path('artifacts')

st.set_page_config(page_title="Diabetes Risk Predictor", layout="centered")
st.title("Diabetes Risk Predictor (Pima Dataset)")

# load artifacts
metadata = json.load(open(ART / 'metadata.json'))
preprocessor = joblib.load(ART / 'preprocessor.joblib')
model = joblib.load(ART / 'best_model.joblib')

feature_names = metadata['feature_names']

st.write("Enter patient details:")

with st.form("patient_form"):
    inputs = {}
    for f in feature_names:
        # reasonable defaults
        default = 0.0
        if 'Pregnancies' in f: default = 0
        if 'Age' in f: default = 33
        inputs[f] = st.number_input(f, value=float(default))
    submitted = st.form_submit_button("Predict")

if submitted:
    X = pd.DataFrame([inputs])[feature_names]
    Xt = preprocessor.transform(X)  # if pipeline expects raw, adjust accordingly
    # Note: our preprocessor already saved transformed data; but it also can transform raw numeric DataFrame
    # If preprocessor was a ColumnTransformer expecting original columns, then we need to ensure same input format.
    # Here we assume the preprocessor expects the numeric columns in metadata numeric order.
    try:
        prob = model.predict_proba(Xt)[:,1][0] if hasattr(model, 'predict_proba') else None
        pred = model.predict(Xt)[0]
        st.metric("Predicted probability (positive for diabetes)", f"{prob:.3f}" if prob is not None else "N/A")
        st.write("Predicted class (1 = diabetes, 0 = no diabetes):", int(pred))
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.markdown("---")
st.write("Model explainability (SHAP):")
if (ART / 'shap_summary.png').exists():
    st.image(str(ART / 'shap_summary.png'), use_column_width=True)
else:
    st.write("SHAP plot not found. Run `python src/explain.py --artifacts artifacts` to generate it.")
