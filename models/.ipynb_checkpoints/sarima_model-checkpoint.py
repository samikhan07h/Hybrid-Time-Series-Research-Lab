from statsmodels.tsa.statespace.sarimax import SARIMAX
import numpy as np


def train_sarima(train_series, forecast_steps):

    model = SARIMAX(
        train_series,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),   # weekly seasonality (daily data)
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    fitted_model = model.fit(disp=False)
    forecast = fitted_model.forecast(steps=forecast_steps)

    forecast = np.maximum(forecast, 0)   # avoid negative sales
    return forecast