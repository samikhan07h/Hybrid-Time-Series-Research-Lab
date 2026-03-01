import pandas as pd
import numpy as np

from models.sarima_model import train_sarima
from models.prophet_model import train_prophet
from models.xgb_model import train_xgb, create_features

from features.feature_engineering import (
    create_time_features,
    create_lag_features,
    create_rolling_features
)

from tuning.xgb_tuning import tune_xgb
from diagnostics.residual_analysis import analyze_residuals
from explainability.shap_analysis import explain_model
from utils.metrics import evaluate


class ResearchPipeline:

    def __init__(self, df, date_col, target_col,
                 use_features=True,
                 use_tuning=False,
                 run_diagnostics=False,
                 run_explainability=False):

        self.df = df.copy()
        self.date_col = date_col
        self.target_col = target_col

        self.use_features = use_features
        self.use_tuning = use_tuning
        self.run_diagnostics = run_diagnostics
        self.run_explainability = run_explainability

        self.prepare_series()

    # =====================================================
    # Data Preparation
    # =====================================================

    def prepare_series(self):

        self.df[self.date_col] = pd.to_datetime(self.df[self.date_col])
        self.df.sort_values(self.date_col, inplace=True)

        daily = (
            self.df
            .groupby(self.date_col)[self.target_col]
            .sum()
            .reset_index()
        )

        if self.use_features:
            daily = create_time_features(daily, self.date_col)
            daily = create_lag_features(daily, self.target_col)
            daily = create_rolling_features(daily, self.target_col)
            daily.dropna(inplace=True)

        self.feature_df = daily
        self.dates = daily[self.date_col]
        self.series = daily[self.target_col].values

    # =====================================================
    # Train-Test Split (Time Based)
    # =====================================================

    def train_test_split(self):

        split = int(len(self.series) * 0.8)

        self.train = self.series[:split]
        self.test = self.series[split:]
        self.test_dates = self.dates.iloc[split:]

    # =====================================================
    # Model Training
    # =====================================================

    def run_models(self):

        # -----------------------------
        # 1️⃣ SARIMA
        # -----------------------------
        self.sarima_pred = train_sarima(self.train, len(self.test))

        # -----------------------------
        # 2️⃣ Prophet
        # -----------------------------
        prophet_df = pd.DataFrame({
            "ds": self.dates.iloc[:len(self.train)],
            "y": self.train
        })

        self.prophet_pred, self.prophet_lower, self.prophet_upper = \
            train_prophet(prophet_df, len(self.test))

        # -----------------------------
        # 3️⃣ XGBoost
        # -----------------------------
        lag = 14

        if self.use_tuning:

            X, y = create_features(self.train, lag=lag)

            # Save feature names for importance
            self.feature_names = [f"lag_{i}" for i in range(lag, 0, -1)]

            self.xgb_model, best_params = tune_xgb(X, y)

            # Recursive forecasting using tuned model
            preds = []
            last_window = self.train[-lag:].tolist()

            for _ in range(len(self.test)):
                pred = self.xgb_model.predict([last_window])[0]
                pred = max(pred, 0)
                preds.append(pred)

                last_window.append(pred)
                last_window.pop(0)

            self.xgb_pred = np.array(preds)

        else:
            # If not tuning, train normally
            self.xgb_pred = train_xgb(self.train, len(self.test))
            self.xgb_model = None
            self.feature_names = None

        # -----------------------------
        # 4️⃣ Adaptive Weighted Ensemble
        # -----------------------------
        prophet_rmse = evaluate(self.test, self.prophet_pred)["RMSE"]
        xgb_rmse = evaluate(self.test, self.xgb_pred)["RMSE"]

        inv_prophet = 1 / prophet_rmse
        inv_xgb = 1 / xgb_rmse

        w_prophet = inv_prophet / (inv_prophet + inv_xgb)
        w_xgb = inv_xgb / (inv_prophet + inv_xgb)

        self.ensemble_pred = (
            w_prophet * self.prophet_pred +
            w_xgb * self.xgb_pred
        )

        # -----------------------------
        # 5️⃣ Diagnostics
        # -----------------------------
        if self.run_diagnostics:
            analyze_residuals(self.test, self.prophet_pred)

        # -----------------------------
        # 6️⃣ Explainability
        # -----------------------------
        if self.run_explainability and self.use_tuning:
            explain_model(self.xgb_model, X)

    # =====================================================
    # Evaluation
    # =====================================================

    def evaluate_models(self):

        results = {
            "Prophet": evaluate(self.test, self.prophet_pred),
            "XGB": evaluate(self.test, self.xgb_pred),
            "Ensemble": evaluate(self.test, self.ensemble_pred),
            "SARIMA": evaluate(self.test, self.sarima_pred)
        }

        return results