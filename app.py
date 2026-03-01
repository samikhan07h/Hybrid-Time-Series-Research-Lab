import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import sqlite3

from pipeline import ResearchPipeline

st.set_page_config(layout="wide")

st.title("Hybrid Time Series Research Lab")
st.markdown("Experimental Hybrid Statistical + Machine Learning Forecasting Framework")

# =====================================================
# Sidebar – Research Controls
# =====================================================

st.sidebar.header("Research Controls")

use_features = st.sidebar.checkbox("Enable Feature Engineering", True)
use_tuning = st.sidebar.checkbox("Enable Hyperparameter Tuning", False)
run_diagnostics = st.sidebar.checkbox("Run Residual Diagnostics", False)
run_explainability = st.sidebar.checkbox("Run SHAP Explainability", False)

# =====================================================
# Data Source Selection
# =====================================================

st.header("Data Source")

data_source = st.radio(
    "Select Data Source",
    ("CSV Upload", "SQL Database")
)

df = None

# =====================================================
# CSV OPTION
# =====================================================

if data_source == "CSV Upload":
    file = st.file_uploader("Upload Retail Sales CSV", type=["csv"])
    if file:
        df = pd.read_csv(file)

# =====================================================
# SQL OPTION
# =====================================================

elif data_source == "SQL Database":
    st.subheader("SQLite Connection")

    db_path = st.text_input("Enter SQLite DB Path (e.g., sales.db)")
    table_name = st.text_input("Enter Table Name")

    if db_path and table_name:
        try:
            conn = sqlite3.connect(db_path)
            df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
            st.success("Database connected successfully!")
        except Exception as e:
            st.error(f"Database Error: {e}")

# =====================================================
# RUN PIPELINE
# =====================================================

if df is not None:

    # Safe auto-detection
    date_cols = [c for c in df.columns if "date" in c.lower()]
    sales_cols = [c for c in df.columns if "sales" in c.lower()]

    if not date_cols or not sales_cols:
        st.error("Dataset must contain columns with 'date' and 'sales' in their names.")
        st.stop()

    date_col = date_cols[0]
    target_col = sales_cols[0]

    # Initialize Pipeline
    pipeline = ResearchPipeline(
        df,
        date_col,
        target_col,
        use_features=use_features,
        use_tuning=use_tuning,
        run_diagnostics=run_diagnostics,
        run_explainability=run_explainability
    )

    pipeline.train_test_split()
    pipeline.run_models()

    results = pipeline.evaluate_models()

    best_model = min(results, key=lambda x: results[x]["RMSE"])

    # =====================================================
    # Benchmark Results
    # =====================================================

    st.header("Benchmark Results")

    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values("RMSE")

    st.dataframe(
        results_df.style.highlight_min(
            subset=["RMSE"],
            color="lightgreen"
        )
    )

    st.success(f"Best Model (Lowest RMSE): {best_model}")

    # =====================================================
    # RMSE Comparison Plot
    # =====================================================

    st.header("Model Comparison (RMSE)")

    fig, ax = plt.subplots()
    ax.bar(results_df.index, results_df["RMSE"])
    ax.set_ylabel("RMSE")
    ax.set_title("RMSE Comparison")
    st.pyplot(fig)

    # =====================================================
    # Train-Test Split Plot
    # =====================================================

    st.header("Train-Test Split")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        pipeline.dates.iloc[:len(pipeline.train)],
        pipeline.train,
        label="Training"
    )

    ax.plot(
        pipeline.test_dates,
        pipeline.test,
        label="Test"
    )

    ax.axvline(pipeline.test_dates.iloc[0], linestyle="--")
    ax.legend()

    st.pyplot(fig)

    # =====================================================
    # Forecast vs Actual
    # =====================================================

    st.header("Forecast vs Actual")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        pipeline.test_dates,
        pipeline.test,
        label="Actual"
    )

    ax.plot(
        pipeline.test_dates,
        pipeline.prophet_pred,
        label="Prophet Forecast"
    )

    ax.plot(
        pipeline.test_dates,
        pipeline.ensemble_pred,
        label="Ensemble Forecast"
    )

    ax.fill_between(
        pipeline.test_dates,
        pipeline.prophet_lower,
        pipeline.prophet_upper,
        alpha=0.2
    )

    ax.legend()
    st.pyplot(fig)

    # =====================================================
    # Feature Importance (Step 3)
    # =====================================================

    if use_tuning and pipeline.xgb_model is not None:

        st.header("XGBoost Feature Importance")

        importances = pipeline.xgb_model.feature_importances_
        feature_names = pipeline.feature_names

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=False)

        st.bar_chart(importance_df.set_index("Feature"))
        st.dataframe(importance_df)

    # =====================================================
    # Download Forecast
    # =====================================================

    st.header("Download Forecast")

    forecast_df = pd.DataFrame({
        "Date": pipeline.test_dates,
        "Actual": pipeline.test,
        "Prophet_Forecast": pipeline.prophet_pred,
        "Ensemble_Forecast": pipeline.ensemble_pred,
        "Lower_CI": pipeline.prophet_lower,
        "Upper_CI": pipeline.prophet_upper
    })

    st.download_button(
        "Download Forecast CSV",
        forecast_df.to_csv(index=False),
        "research_forecast.csv",
        "text/csv"
    )