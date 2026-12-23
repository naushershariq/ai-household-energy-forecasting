"""Streamlit entry point for the household energy dashboard."""

import streamlit as st

st.set_page_config(page_title="Household energy forecasting", page_icon=":material/monitoring:", layout="wide")

from src.dashboard import (
    anomaly_view, forecast_view, historical_view, model_view, overview_view,
)

page = st.navigation([
    st.Page(overview_view, title="Overview", icon=":material/home:", default=True),
    st.Page(historical_view, title="Historical analysis", icon=":material/bar_chart:"),
    st.Page(forecast_view, title="Seven-day forecast", icon=":material/insights:"),
    st.Page(anomaly_view, title="Anomaly detection", icon=":material/flag:"),
    st.Page(model_view, title="Model performance", icon=":material/model_training:"),
])

try:
    page.run()
except (OSError, ValueError, KeyError, TypeError) as exc:
    st.error(f"Unable to display this section. {exc}")
    st.caption("Prepare the data and generate the required reports using the commands in README.md.")
