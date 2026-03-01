import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from pipeline import ForecastPipeline

st.set_page_config(layout="wide")
st.title("Retail Sales Forecasting System")

file = st.file_uploader("Upload Retail Sales CSV", type=["csv"])

if file:
    df = pd.read_csv(file)

    date_col = [c for c in df.columns if "date" in c.lower()][0]
    target_col = [c for c in df.columns if "sales" in c.lower()][0]

    df[date_col] = pd.to_datetime(df[date_col])
    df.sort_values(by=date_col, inplace=True)

    pipeline = ForecastPipeline(df, date_col, target_col)
    pipeline.train_test_split()
    pipeline.run_models()

    results = pipeline.evaluate_models()
    best = pipeline.best_model(results)

    # -------- Benchmark Table --------
    st.subheader("Benchmark Results")

    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values("RMSE")

    st.dataframe(
        results_df.style.highlight_min(
            subset=["RMSE"],
            color="lightgreen"
        )
    )

    st.success(f"Best Model (Lowest RMSE): {best}")

    # -------- RMSE Comparison Chart --------
    st.subheader("Model Comparison (RMSE)")

    fig, ax = plt.subplots()
    ax.bar(results_df.index, results_df["RMSE"])
    ax.set_ylabel("RMSE")
    st.pyplot(fig)

    # -------- Train-Test Visualization --------
    st.subheader("Train-Test Split")

    fig, ax = plt.subplots(figsize=(12,5))
    ax.plot(pipeline.dates.iloc[:len(pipeline.train)], pipeline.train, label="Training")
    ax.plot(pipeline.test_dates, pipeline.test, label="Test")
    ax.axvline(pipeline.test_dates.iloc[0], linestyle="--")
    ax.legend()
    st.pyplot(fig)

    # -------- Forecast vs Actual --------
    st.subheader("Forecast vs Actual")

    fig, ax = plt.subplots(figsize=(12,5))
    ax.plot(pipeline.test_dates, pipeline.test, label="Actual")

    ax.plot(
        pipeline.test_dates,
        pipeline.prophet_pred,
        label="Prophet Forecast"
    )

    ax.fill_between(
        pipeline.test_dates,
        pipeline.prophet_lower,
        pipeline.prophet_upper,
        alpha=0.3
    )

    ax.legend()
    st.pyplot(fig)

    # -------- Download Forecast --------
    st.subheader("Download Forecast")

    forecast_df = pd.DataFrame({
        "Date": pipeline.test_dates,
        "Actual": pipeline.test,
        "Prophet_Forecast": pipeline.prophet_pred,
        "Lower_CI": pipeline.prophet_lower,
        "Upper_CI": pipeline.prophet_upper
    })

    st.download_button(
        "Download Forecast CSV",
        forecast_df.to_csv(index=False),
        "forecast.csv",
        "text/csv"
    )