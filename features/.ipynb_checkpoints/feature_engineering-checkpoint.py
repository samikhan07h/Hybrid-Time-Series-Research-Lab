import pandas as pd
import numpy as np

def create_time_features(df, date_col):

    df["year"] = df[date_col].dt.year
    df["month"] = df[date_col].dt.month
    df["day"] = df[date_col].dt.day
    df["dayofweek"] = df[date_col].dt.dayofweek
    df["weekofyear"] = df[date_col].dt.isocalendar().week.astype(int)
    df["quarter"] = df[date_col].dt.quarter

    return df


def create_lag_features(df, target_col, lags=[7,14,30]):

    for lag in lags:
        df[f"lag_{lag}"] = df[target_col].shift(lag)

    return df


def create_rolling_features(df, target_col):

    df["rolling_mean_7"] = df[target_col].rolling(7).mean()
    df["rolling_std_7"] = df[target_col].rolling(7).std()

    return df