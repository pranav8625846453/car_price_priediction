"""Simple Streamlit form for the used car price API."""

from __future__ import annotations

import os
from typing import Any
from dotenv import load_dotenv

import requests
import streamlit as st

load_dotenv()
API_URL = os.getenv("CAR_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_SECONDS = 20

st.set_page_config(page_title="Used car price estimator", page_icon="🚗")
st.title("Used car price estimator")
st.write("Enter the car details to get an estimated price from the model.")


def get_api_data(path: str) -> dict[str, Any]:
    """Read data from one endpoint on the FastAPI backend."""
    response = requests.get(f"{API_URL}{path}", timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=1800)
def load_options() -> dict[str, Any]:
    return get_api_data("/options")


@st.cache_data(ttl=300)
def load_analytics() -> dict[str, Any]:
    return get_api_data("/analytics")


try:
    options = load_options()
    analytics = load_analytics()
except requests.RequestException:
    st.error("The API is unavailable. Start it with `python -m uvicorn backend.main:app --reload`.")
    st.stop()

categories = options["categories"]
make_models = options["make_models"]

metric_columns = st.columns(2)
metric_columns[0].metric("Listings in dataset", f"{analytics['listing_count']:,}")
metric_columns[1].metric("Average listed price", f"₹{analytics['average_price']:,.0f}")

make = st.selectbox("Make", categories["Make"])
model_options = make_models.get(make, categories["Model"])
model = st.selectbox("Model", model_options)

with st.form("car_details"):
    year_column, distance_column = st.columns(2)
    year = year_column.number_input("Year", min_value=1980, max_value=2035, value=2018)
    kilometer = distance_column.number_input(
        "Kilometers driven", min_value=0, max_value=2_000_000, value=50_000, step=1_000
    )

    selected_categories: dict[str, str] = {}
    category_columns = st.columns(2)
    category_fields = [
        "Fuel Type", "Transmission", "Location", "Color", "Owner", "Seller Type", "Drivetrain"
    ]
    for index, field in enumerate(category_fields):
        selected_categories[field] = category_columns[index % 2].selectbox(field, categories[field])

    st.subheader("Vehicle specifications")
    engine = st.text_input("Engine", value="1198 cc")
    max_power = st.text_input("Max Power", value="87 bhp @ 6000 rpm")
    max_torque = st.text_input("Max Torque", value="109 Nm @ 4500 rpm")
    size_columns = st.columns(3)
    length = size_columns[0].number_input("Length (mm)", min_value=0.0, value=3990.0)
    width = size_columns[1].number_input("Width (mm)", min_value=0.0, value=1680.0)
    height = size_columns[2].number_input("Height (mm)", min_value=0.0, value=1505.0)
    seating = st.number_input("Seating capacity", min_value=1.0, value=5.0)
    fuel_tank = st.number_input("Fuel tank capacity (L)", min_value=0.0, value=40.0)
    submitted = st.form_submit_button("Estimate price", type="primary")

if submitted:
    features = {
        "Make": make,
        "Model": model,
        "Year": int(year),
        "Kilometer": int(kilometer),
        **selected_categories,
        "Engine": engine,
        "Max Power": max_power,
        "Max Torque": max_torque,
        "Length": length,
        "Width": width,
        "Height": height,
        "Seating Capacity": seating,
        "Fuel Tank Capacity": fuel_tank,
    }
    try:
        response = requests.post(
            f"{API_URL}/predict", json={"features": features}, timeout=TIMEOUT_SECONDS
        )
        response.raise_for_status()
        prediction = response.json()["predicted_price"]
    except requests.RequestException as error:
        detail = error.response.text if error.response is not None else str(error)
        st.error(f"Could not estimate the price: {detail}")
    else:
        st.success(f"Estimated price: ₹{prediction:,.0f}")
