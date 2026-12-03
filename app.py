"""Streamlit UI for the House Price Prediction System."""
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

@st.cache_resource
def load():
    model = joblib.load("model.pkl")
    info = json.load(open("model_info.json"))
    return model, info

try:
    model, info = load()
except FileNotFoundError:
    st.error("model.pkl not found. Run `python generate_data.py` then `python train_model.py` first.")
    st.stop()

st.title("🏠 House Price Prediction System")
st.caption("Linear Regression model · Python, Pandas, NumPy, Scikit-learn, Streamlit")

st.subheader("Property details")
c1, c2 = st.columns(2)
with c1:
    area = st.number_input("Area (sq ft)", 300, 5000, 1200, step=50)
    bedrooms = st.slider("Bedrooms", 1, 6, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)
    floor = st.slider("Floor", 0, 30, 5)
    parking = st.slider("Parking spots", 0, 3, 1)
with c2:
    age = st.slider("Age of property (years)", 0, 50, 8)
    dist = st.slider("Distance to city centre (km)", 0.5, 40.0, 8.0, step=0.5)
    amenities = st.slider("Amenities score (0-10)", 0, 10, 6)
    tier = st.selectbox("City tier", [1, 2, 3], format_func=lambda t: {1: "Tier 1 (Metro)", 2: "Tier 2", 3: "Tier 3"}[t])

if st.button("Predict price", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "age_years": age, "floor": floor, "parking": parking,
        "distance_to_center_km": dist, "amenities_score": amenities, "city_tier": tier,
    }])
    price = max(float(model.predict(row)[0]), 0)
    mae = info["metrics"]["mae_lakhs"]
    st.success(f"Estimated price: ₹ {price:,.2f} lakhs  (≈ ₹ {price/100:,.2f} crore)")
    st.caption(f"Typical error of this model: about ± ₹ {mae:,.1f} lakhs")

with st.expander("Model performance"):
    m = info["metrics"]
    a, b, c = st.columns(3)
    a.metric("R² score", m["r2"]); b.metric("MAE (lakhs)", m["mae_lakhs"]); c.metric("RMSE (lakhs)", m["rmse_lakhs"])
    try:
        st.image("feature_importance.png"); st.image("actual_vs_predicted.png")
    except Exception:
        pass
