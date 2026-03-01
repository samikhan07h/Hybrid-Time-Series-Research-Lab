from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor

def tune_xgb(X, y):

    param_grid = {
        "n_estimators": [200,300,500],
        "max_depth": [3,5,7],
        "learning_rate": [0.01,0.05,0.1]
    }

    model = XGBRegressor(random_state=42)

    grid = GridSearchCV(
        model,
        param_grid,
        cv=3,
        scoring="neg_root_mean_squared_error",
        verbose=1
    )

    grid.fit(X, y)

    return grid.best_estimator_, grid.best_params_