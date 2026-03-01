from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor


def tune_xgb(X, y):

    param_grid = {
        "n_estimators": [200, 300],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1]
    }

    tscv = TimeSeriesSplit(n_splits=3)

    model = XGBRegressor(random_state=42)

    grid = GridSearchCV(
        model,
        param_grid,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        verbose=0
    )

    grid.fit(X, y)

    return grid.best_estimator_, grid.best_params_