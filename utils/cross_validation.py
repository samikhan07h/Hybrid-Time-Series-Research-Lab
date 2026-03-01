from sklearn.model_selection import TimeSeriesSplit
import numpy as np
from utils.metrics import evaluate


def time_series_cv(series, model_func, splits=5):

    tscv = TimeSeriesSplit(n_splits=splits)
    metrics_list = []

    for train_idx, test_idx in tscv.split(series):
        train, test = series[train_idx], series[test_idx]
        preds = model_func(train, len(test))
        metrics = evaluate(test, preds)
        metrics_list.append(metrics["RMSE"])

    return round(np.mean(metrics_list), 2)