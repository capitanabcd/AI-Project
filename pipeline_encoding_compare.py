"""Compare three ways to handle high-cardinality columns."""
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from pipeline_config import RANDOM_STATE
from pipeline_preprocessing import make_preprocessor


def compare_encodings(X_train, y_train, BIN=None, cv=None):
    cv = cv or KFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, mode in [
        ("high-cardinality columns dropped", "drop"),
        ("one-hot encoding (min_frequency=5)", "ohe"),
        ("out-of-fold target encoding", "te"),
    ]:
        pipe = Pipeline([("prep", make_preprocessor(mode, BIN=BIN)),
                         ("model", Ridge(alpha=1.0))])
        res = cross_validate(pipe, X_train, y_train, cv=cv,
                             scoring={"r2": "r2",
                                      "rmse": "neg_root_mean_squared_error"})
        n_cols = make_preprocessor(mode, BIN=BIN)\
            .fit(X_train, y_train).transform(X_train).shape[1]
        rows.append({"encoding": name, "n_columns": n_cols,
                     "cv_r2_mean": res["test_r2"].mean(),
                     "cv_r2_std": res["test_r2"].std(),
                     "cv_rmse_log": -res["test_rmse"].mean()})
    return pd.DataFrame(rows).set_index("encoding").round(4)