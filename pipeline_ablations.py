"""Ablation study: feature pipeline variants, and log-target vs raw-target."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline

from pipeline_config import NUM, BIN_BASE, RANDOM_STATE
from pipeline_modeling import make_model


SCENARIOS = [
    "1. Minimal (numeric + binary only, imputed, no encoding/capping/scaling, no selection)",
    "2. Full preprocessing, all features",
    "3. Full preprocessing + selected features (final)",
]


def _make_scenario(est, scenario, selected, BIN):
    if scenario.startswith("1."):
        prep = ColumnTransformer(
            [("num", SimpleImputer(strategy="median"), NUM + BIN_BASE)],
            remainder="drop").set_output(transform="pandas")
        return Pipeline([("prep", prep), ("model", est)])
    if scenario.startswith("2."):
        return make_model(est, BIN=BIN)
    return make_model(est, selected, BIN=BIN)


def pipeline_ablations(models, selected, X_train, y_train, BIN, cv=None):
    cv = cv or KFold(5, shuffle=True, random_state=RANDOM_STATE)
    eff = {}
    for sc in SCENARIOS:
        for name, est in models.items():
            res = cross_validate(
                _make_scenario(clone(est), sc, selected, BIN),
                X_train, y_train, cv=cv,
                scoring={"r2": "r2",
                         "rmse": "neg_root_mean_squared_error"})
            eff[(sc, name)] = {"cv_rmse": -res["test_rmse"].mean(),
                               "cv_r2": res["test_r2"].mean()}
    eff = pd.DataFrame(eff).T
    return (eff["cv_rmse"].unstack().loc[SCENARIOS].round(3),
            eff["cv_r2"].unstack().loc[SCENARIOS].round(3))


def target_transform_ablation(final_pipe, selected, df_fe, X_train, y_train,
                              BIN, cv=None):
    cv = cv or KFold(5, shuffle=True, random_state=RANDOM_STATE)
    y_raw_train = df_fe.loc[X_train.index, "revenue"]
    est = clone(final_pipe.named_steps["model"])
    p_log = np.expm1(cross_val_predict(
        make_model(clone(est), selected, BIN=BIN), X_train, y_train, cv=cv))
    p_raw = np.clip(cross_val_predict(
        make_model(clone(est), selected, BIN=BIN), X_train, y_raw_train, cv=cv),
        0, None)

    def row(p):
        return {"MAE ($M)": mean_absolute_error(y_raw_train, p) / 1e6,
                "RMSE ($M)": float(np.sqrt(mean_squared_error(y_raw_train, p)) / 1e6),
                "R2 (USD)": r2_score(y_raw_train, p),
                "Median abs % error": float(np.median(
                    np.abs(p - y_raw_train) / y_raw_train) * 100),
                "RMSE on log scale": float(np.sqrt(mean_squared_error(
                    np.log1p(y_raw_train), np.log1p(p))))}

    return pd.DataFrame({"trained on raw revenue": row(p_raw),
                         "trained on log1p(revenue)": row(p_log)}).T.round(3)