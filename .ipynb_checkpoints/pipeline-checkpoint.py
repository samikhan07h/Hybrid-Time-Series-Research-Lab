import pandas as pd
import numpy as np

from models.sarima_model import train_sarima
from models.prophet_model import train_prophet
from models.xgb_model import train_xgb
from utils.metrics import evaluate
from utils.cross_validation import time_series_cv


class ForecastPipeline:

    def __init__(self, df, date_col, target_col):
        self.df = df
        self.date_col = date_col
        self.target_col = target_col
        self.prepare_series()

    def prepare_series(self):
        daily = self.df.groupby(self.date_col)[self.target_col].sum().reset_index()
        self.dates = daily[self.date_col]
        self.series = daily[self.target_col].values

    def train_test_split(self):
        split = int(len(self.series) * 0.8)
        self.train = self.series[:split]
        self.test = self.series[split:]
        self.test_dates = self.dates.iloc[split:]

    def run_models(self):

        # SARIMA
        self.sarima_pred = train_sarima(self.train, len(self.test))

        # Prophet
        prophet_df = pd.DataFrame({
            "ds": self.dates.iloc[:len(self.train)],
            "y": self.train
        })

        self.prophet_pred, self.prophet_lower, self.prophet_upper = \
            train_prophet(prophet_df, len(self.test))

        # XGBoost
        self.xgb_pred = train_xgb(self.train, len(self.test))

        # Ensemble (average of Prophet + XGB)
        self.ensemble_pred = (self.prophet_pred + self.xgb_pred) / 2

    def evaluate_models(self):

        results = {
            "Prophet": evaluate(self.test, self.prophet_pred),
            "XGBoost": evaluate(self.test, self.xgb_pred),
            "Ensemble": evaluate(self.test, self.ensemble_pred),
            "SARIMA": evaluate(self.test, self.sarima_pred)
        }

        return results

    def best_model(self, results):
        return min(results, key=lambda x: results[x]["RMSE"])

    def cross_validate(self):
        return time_series_cv(self.series, train_sarima)