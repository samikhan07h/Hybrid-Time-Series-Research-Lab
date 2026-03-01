from prophet import Prophet
import pandas as pd

def train_prophet(train_df, forecast_steps):

    model = Prophet(
        interval_width=0.95,
        daily_seasonality=True
    )

    model.fit(train_df)

    future = model.make_future_dataframe(periods=forecast_steps)
    forecast = model.predict(future)

    preds = forecast["yhat"].iloc[-forecast_steps:].values
    lower = forecast["yhat_lower"].iloc[-forecast_steps:].values
    upper = forecast["yhat_upper"].iloc[-forecast_steps:].values

    return preds, lower, upper