"""Web app: enter a penguin's measurements and get its predicted species.

Run:  streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from explain import explain

ROOT = Path(__file__).parent

st.set_page_config(page_title="Penguin Species Predictor", page_icon="🐧")
st.title("🐧 Penguin Species Predictor")
st.caption("Enter the measurements to see the species and the reasons.")

if not (ROOT / "results" / "model.joblib").exists():
    st.error("Model not found. Run  python train.py  first.")
    st.stop()

model = joblib.load(ROOT / "results" / "model.joblib")
data = pd.read_csv(ROOT / "data" / "penguins.csv")

left, right = st.columns(2)
penguin = {
    "island": left.selectbox("Island", ["Biscoe", "Dream", "Torgersen"]),
    "sex": right.selectbox("Sex", ["MALE", "FEMALE"]),
    "bill_length_mm": left.number_input("Bill length (mm)", 30.0, 65.0, 47.5),
    "bill_depth_mm": right.number_input("Bill depth (mm)", 13.0, 22.0, 15.0),
    "flipper_length_mm": left.number_input("Flipper length (mm)", 170, 235, 217),
    "body_mass_g": right.number_input("Body mass (g)", 2500, 6500, 5000, step=50),
}

if st.button("Predict species", type="primary"):
    row = pd.DataFrame([penguin])
    species = model.predict(row)[0]
    confidence = model.predict_proba(row).max()
    st.success(f"Predicted species: **{species}** ({confidence:.1%} confidence)")
    st.subheader("Reasons")
    for reason in explain(penguin, species, data):
        st.write("- " + reason)
    st.caption("The reasons compare averages. They are not the model's internal calculation.")
