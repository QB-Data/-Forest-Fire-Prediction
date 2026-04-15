"""
Forest Fire Prediction - Interactive Demo App
Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Forest Fire Predictor", page_icon="🔥", layout="wide")


@st.cache_resource
def load_model():
    """Load the trained model, or train one if not saved yet."""
    model_path = "models/random_forest_model.pkl"
    scaler_path = "models/scaler.pkl"

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        return model, scaler

    # Train from scratch if no saved model
    df = pd.read_csv("data/Algerian_forest_fires.csv")
    df["Classes"] = df["Classes"].str.strip().str.lower()
    df["fire"] = (df["Classes"] == "fire").astype(int)

    feature_cols = [
        "Temperature", "RH", "Ws", "Rain",
        "FFMC", "DMC", "DC", "ISI", "BUI", "FWI",
    ]
    X = df[feature_cols]
    y = df["fire"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)

    os.makedirs("models", exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    return model, scaler


@st.cache_data
def load_data():
    return pd.read_csv("data/Algerian_forest_fires.csv")


model, scaler = load_model()
df = load_data()

# --- Header ---
st.title("Forest Fire Prediction System")
st.markdown(
    "Predict whether a forest fire will occur based on weather conditions "
    "and fire danger indices. Built using the Algerian Forest Fires dataset."
)

tab1, tab2, tab3 = st.tabs(["Predict", "Explore Data", "About"])

# --- Tab 1: Prediction ---
with tab1:
    st.header("Enter Weather Conditions")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Weather")
        temp = st.slider("Temperature (C)", 20.0, 45.0, 32.0, 0.5)
        rh = st.slider("Relative Humidity (%)", 20, 100, 50)
        ws = st.slider("Wind Speed (km/h)", 5, 30, 15)
        rain = st.slider("Rainfall (mm)", 0.0, 20.0, 0.0, 0.1)

    with col2:
        st.subheader("Fuel Moisture")
        ffmc = st.slider("FFMC (Fine Fuel Moisture)", 28.0, 93.0, 70.0, 0.1)
        dmc = st.slider("DMC (Duff Moisture)", 1.0, 66.0, 20.0, 0.1)
        dc = st.slider("DC (Drought Code)", 7.0, 221.0, 80.0, 0.1)

    with col3:
        st.subheader("Fire Spread")
        isi = st.slider("ISI (Initial Spread Index)", 0.0, 19.0, 5.0, 0.1)
        bui = st.slider("BUI (Buildup Index)", 1.0, 68.0, 20.0, 0.1)
        fwi = st.slider("FWI (Fire Weather Index)", 0.0, 32.0, 8.0, 0.1)

    if st.button("Predict Fire Risk", type="primary", use_container_width=True):
        input_data = np.array([[temp, rh, ws, rain, ffmc, dmc, dc, isi, bui, fwi]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]

        st.divider()
        if prediction == 1:
            st.error(
                f"**HIGH FIRE RISK** - {probability[1]*100:.0f}% probability of fire"
            )
            st.markdown(
                "These conditions are favorable for fire ignition and spread. "
                "Increased monitoring and resource deployment recommended."
            )
        else:
            st.success(
                f"**LOW FIRE RISK** - {probability[0]*100:.0f}% probability of no fire"
            )
            st.markdown(
                "Current conditions suggest low fire danger. "
                "Continue standard monitoring protocols."
            )

        # Show feature contribution
        st.subheader("Input Summary")
        input_df = pd.DataFrame(
            {
                "Feature": [
                    "Temperature", "Humidity", "Wind Speed", "Rainfall",
                    "FFMC", "DMC", "DC", "ISI", "BUI", "FWI",
                ],
                "Value": [temp, rh, ws, rain, ffmc, dmc, dc, isi, bui, fwi],
            }
        )
        st.dataframe(input_df, use_container_width=True, hide_index=True)

# --- Tab 2: Data Explorer ---
with tab2:
    st.header("Dataset Overview")
    st.dataframe(df.head(20), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Records", len(df))
        fire_count = (df["Classes"].str.strip().str.lower() == "fire").sum()
        st.metric("Fire Events", fire_count)
    with col2:
        st.metric("Regions", df["Region"].nunique())
        st.metric("Fire Rate", f"{fire_count/len(df)*100:.1f}%")

# --- Tab 3: About ---
with tab3:
    st.header("About This Project")
    st.markdown("""
    **What it does:** Predicts forest fire occurrence using weather data and
    fire danger indices from the Fire Weather Index (FWI) system.

    **Dataset:** Algerian Forest Fires dataset covering two regions
    (Bejaia and Sidi Bel-Abbes) during the 2012 fire season.

    **Methods used:**
    - K-Means Clustering to identify fire risk groups
    - Random Forest Classification for fire/no-fire prediction
    - Feature importance analysis to find key fire drivers

    **Key finding:** The FWI system components (especially FFMC, ISI, and FWI)
    are the strongest predictors, which makes sense since they were designed by
    forestry scientists specifically to measure fire danger.
    """)
