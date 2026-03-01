# Hybrid Time Series Research Lab

An advanced hybrid time-series forecasting system combining statistical modeling and machine learning for retail sales prediction.

This project integrates Prophet, SARIMA, and XGBoost with adaptive weighted ensembling, TimeSeries cross-validation, feature engineering, and model interpretability.

---

## 🚀 Project Objective

Retail demand forecasting requires capturing:

- Trend
- Seasonality
- Autocorrelation
- Non-linear dependencies

This system builds a hybrid modeling framework that combines classical time-series methods with gradient boosting models to improve predictive robustness.

---

## 🏗️ Architecture

Data Input (CSV / SQLite)
        ↓
Feature Engineering
        ↓
Train-Test Time-Based Split
        ↓
Model Training:
    - SARIMA
    - Prophet
    - XGBoost (with TimeSeriesSplit tuning)
        ↓
Adaptive Weighted Ensemble
        ↓
Evaluation (RMSE, MAE, MAPE)
        ↓
Feature Importance & Diagnostics

---

## 🧠 Models Used

### 1️⃣ Prophet
- Captures trend and seasonality
- Provides confidence intervals
- Strong baseline for retail forecasting

### 2️⃣ SARIMA
- Seasonal ARIMA model
- Weekly seasonality handling
- Classical statistical approach

### 3️⃣ XGBoost (ML Model)
- Lag-based feature engineering
- TimeSeriesSplit cross-validation
- Hyperparameter tuning
- Recursive multi-step forecasting

---

## 🔥 Key Features

- Time-based 80/20 split (no leakage)
- TimeSeriesSplit cross-validation
- Lag feature engineering (14-step window)
- Rolling statistics
- Adaptive inverse-RMSE weighted ensemble
- Residual diagnostics
- Feature importance visualization
- Confidence interval forecasting
- Downloadable forecast output
- Modular architecture

---

## 📊 Evaluation Metrics

- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- MAPE (Mean Absolute Percentage Error)

Model weights in ensemble are dynamically assigned using inverse RMSE.

---

## 📁 Project Structure
