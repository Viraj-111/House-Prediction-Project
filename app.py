"""
House Price Prediction System
College-level internship project using Linear Regression and Streamlit.

Dataset note:
house_data.csv is a synthetic educational dataset created for this project.
It is suitable for demonstrating an ML workflow, not for real property valuation.
Replace it with a verified local dataset before making real-world claims.
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "house_data.csv"
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years", "location", "parking"]
TARGET = "price_inr"

@st.cache_resource
def train_model():
    data = pd.read_csv(DATA_PATH)
    X = data[FEATURES]
    y = data[TARGET]

    numeric_features = ["area_sqft", "bedrooms", "bathrooms", "age_years", "parking"]
    categorical_features = ["location"]

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("location", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("regressor", LinearRegression()),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": mean_squared_error(y_test, predictions) ** 0.5,
        "r2": r2_score(y_test, predictions),
        "rows": len(data),
    }
    return model, metrics, data

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction System")
st.write(
    "Estimate a house price using a simple Machine Learning model. "
    "Enter the property details below."
)

try:
    model, metrics, data = train_model()
except FileNotFoundError:
    st.error("Dataset not found. Keep house_data.csv in the same folder as app.py.")
    st.stop()

st.subheader("Enter house details")
col1, col2 = st.columns(2)
with col1:
    area = st.number_input("Area (square feet)", min_value=300, max_value=10000, value=1200, step=50)
    bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5], index=2)
    bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4], index=1)
with col2:
    age = st.number_input("Property age (years)", min_value=0, max_value=100, value=5)
    location = st.selectbox("Location", sorted(data["location"].unique()))
    parking = st.selectbox("Parking spaces", [0, 1, 2], index=1)

if st.button("Predict House Price", type="primary"):
    input_data = pd.DataFrame([{
        "area_sqft": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age_years": age,
        "location": location,
        "parking": parking,
    }])
    predicted_price = model.predict(input_data)[0]
    st.success(f"Estimated price: ₹{predicted_price:,.0f}")
    st.caption("This is an educational estimate, not a certified property valuation.")

with st.expander("Model performance"):
    st.write(f"Dataset records: {metrics['rows']}")
    st.write(f"Mean Absolute Error (MAE): ₹{metrics['mae']:,.0f}")
    st.write(f"Root Mean Squared Error (RMSE): ₹{metrics['rmse']:,.0f}")
    st.write(f"R² score: {metrics['r2']:.3f}")
    st.caption("Metrics are calculated on a held-out test set from the supplied synthetic dataset.")

with st.expander("About this project"):
    st.write(
        "The application uses a Linear Regression model. Numeric fields are standardized "
        "and the location field is converted using one-hot encoding. The dataset supplied "
        "with this project is synthetic and intended for academic demonstration."
    )
