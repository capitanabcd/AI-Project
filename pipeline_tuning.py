"""Randomized hyperparameter search for the best cross-validated model."""
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, ParameterGrid, RandomizedSearchCV

from pipeline_config import RANDOM_STATE
from pipeline_modeling import log_metrics, make_model


GRIDS = {
    "Ridge Regression": {"model__alpha": [0.01, 0.1, 1, 10, 30, 100, 300, 1000]},
    "Random Forest": {"model__n_estimators": [200, 400],
                      "model__max_depth": [None, 6, 10],
                      "model__min_samples_leaf": [1, 3, 5, 10],
                      "model__max_features": [0.33, 0.5, 1.0]},
    "Gradient Boosting": {"model__n_estimators": [100, 200, 400],
                          "model__learning_rate": [0.02, 0.05, 0.1],
                          "model__max_depth": [2, 3, 4],
                          "model__min_samples_leaf": [3, 10, 20],
                          "model__subsample": [0.7, 1.0]},
}


def tune(tune_name, models, selected, X_train, y_train, X_test, y_test,
         cv_tbl, fitted, BIN=None, cv=None):
    cv = cv or KFold(5, shuffle=True, random_state=RANDOM_STATE)
    grid = GRIDS[tune_name]
    search = RandomizedSearchCV(
        make_model(clone(models[tune_name]), selected, BIN=BIN), grid,
        n_iter=min(30, len(ParameterGrid(grid))), cv=cv,
        scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE,
        n_jobs=-1, refit=True).fit(X_train, y_train)

    tuned_pipe = search.best_estimator_
    base_pipe = fitted[tune_name]
    tuned_cv_rmse = -search.best_score_

    cmp = pd.DataFrame({
        "CV RMSE (train)": [cv_tbl.loc[tune_name, "cv_rmse_mean"], tuned_cv_rmse],
        "TEST RMSE": [log_metrics(y_test, base_pipe.predict(X_test))["RMSE"],
                      log_metrics(y_test, tuned_pipe.predict(X_test))["RMSE"]],
        "TEST R2": [log_metrics(y_test, base_pipe.predict(X_test))["R2"],
                    log_metrics(y_test, tuned_pipe.predict(X_test))["R2"]],
        "TEST MAE": [log_metrics(y_test, base_pipe.predict(X_test))["MAE"],
                     log_metrics(y_test, tuned_pipe.predict(X_test))["MAE"]],
    }, index=[f"{tune_name} (default)", f"{tune_name} (tuned)"])

    use_tuned = tuned_cv_rmse <= cv_tbl.loc[tune_name, "cv_rmse_mean"]
    final = tuned_pipe if use_tuned else base_pipe
    final_name = f"{tune_name} (tuned)" if use_tuned else tune_name
    return final, final_name, cmp, search.best_params_


def final_test_table(final_table, final_pipe, X_test, y_test, tune_name):
    """Append the tuned model's metrics to the previously computed final_table."""
    from pipeline_modeling import log_metrics, usd_metrics
    p = final_pipe.predict(X_test)
    final_table.loc[f"{tune_name} (tuned)"] = {**log_metrics(y_test, p),
                                               **usd_metrics(y_test, p)}
    return final_table