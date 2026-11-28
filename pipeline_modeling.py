"""Model construction, evaluation, residuals, and persistence."""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from pipeline_config import DATA, FINAL_MODEL_PATH, PLOT_RC, RANDOM_STATE
from pipeline_preprocessing import make_preprocessor


class KeepColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.reindex(columns=list(self.columns), fill_value=0.0)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns, dtype=object)


def make_model(estimator, keep=None, high_card="te", BIN=None):
    steps = [("prep", make_preprocessor(high_card, BIN=BIN))]
    if keep is not None:
        steps.append(("keep", KeepColumns(keep)))
    steps.append(("model", estimator))
    return Pipeline(steps)


def default_estimators():
    return {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, max_features=0.5,
            random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3,
            subsample=0.8, random_state=RANDOM_STATE),
    }


def fit_all(models, X_train, y_train, selected, BIN=None):
    return {name: make_model(est, selected, BIN=BIN).fit(X_train, y_train)
            for name, est in models.items()}


def log_metrics(yt, yp):
    mse = mean_squared_error(yt, yp)
    return {"MAE": mean_absolute_error(yt, yp), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(yt, yp)}


def usd_metrics(yt_log, yp_log):
    yt, yp = np.expm1(yt_log), np.expm1(yp_log)
    return {
        "MAE ($M)": mean_absolute_error(yt, yp) / 1e6,
        "RMSE ($M)": float(np.sqrt(mean_squared_error(yt, yp)) / 1e6),
        "R2 (USD)": r2_score(yt, yp),
        "Median abs % error": float(np.median(np.abs(yp - yt) / yt) * 100),
        "Within 2x of actual (%)": float(np.mean(np.abs(yt_log - yp_log) < np.log(2)) * 100),
    }


def evaluate(fitted, X_train, X_test, y_train, y_test):
    train_rows, test_rows, usd_rows, preds = {}, {}, {}, {}
    for name, pipe in fitted.items():
        p_tr, p_te = pipe.predict(X_train), pipe.predict(X_test)
        preds[name] = p_te
        train_rows[name] = log_metrics(y_train, p_tr)
        test_rows[name] = log_metrics(y_test, p_te)
        usd_rows[name] = usd_metrics(y_test, p_te)
    results_log = pd.concat({
        "TRAIN": pd.DataFrame(train_rows).T,
        "TEST": pd.DataFrame(test_rows).T,
    }, axis=1)
    results_usd = pd.DataFrame(usd_rows).T
    return results_log, results_usd, preds


def prediction_scatter(y_test, preds):
    plt.rcParams.update(PLOT_RC)
    fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 5), squeeze=False)
    lims = [min(y_test.min(), min(p.min() for p in preds.values())) - 0.5,
            max(y_test.max(), max(p.max() for p in preds.values())) + 0.5]
    for ax, (name, p) in zip(axes[0], preds.items()):
        ax.scatter(y_test, p, alpha=0.6, s=20, color="#4C72B0")
        ax.plot(lims, lims, "r--", label="perfect prediction")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_title(f"{name}\nR2 = {r2_score(y_test, p):.3f}")
        ax.set_xlabel("actual log_revenue"); ax.set_ylabel("predicted log_revenue")
        ax.legend()
    plt.tight_layout()
    return fig


def cross_validate_all(models, X_train, y_train, selected, BIN=None, cv=None):
    cv = cv or KFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows, folds = {}, {}
    for name, est in models.items():
        res = cross_validate(
            make_model(clone(est), selected, BIN=BIN), X_train, y_train, cv=cv,
            scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error",
                     "mae": "neg_mean_absolute_error"},
            return_train_score=True)
        folds[name] = -res["test_rmse"]
        rows[name] = {"cv_r2_mean": res["test_r2"].mean(),
                      "cv_r2_std": res["test_r2"].std(),
                      "cv_rmse_mean": -res["test_rmse"].mean(),
                      "cv_rmse_std": res["test_rmse"].std(),
                      "cv_mae_mean": -res["test_mae"].mean(),
                      "train_r2_mean": res["train_r2"].mean()}
    return pd.DataFrame(rows).T, folds


def residual_diagnostics(final_pipe, X_test, y_test):
    plt.rcParams.update(PLOT_RC)
    pred = final_pipe.predict(X_test)
    resid = y_test - pred
    stats_str = (f"mean={resid.mean():.3f} std={resid.std():.3f} "
                 f"skew={resid.skew():.2f} "
                 f"share>2std={(np.abs(resid) > 2 * resid.std()).mean():.1%}")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].scatter(pred, resid, alpha=0.6, s=20, color="#4C72B0")
    axes[0, 0].axhline(0, color="r", ls="--")
    axes[0, 1].hist(resid, bins=25, color="#55A868", edgecolor="white")
    stats.probplot(resid, dist="norm", plot=axes[1, 0])
    axes[1, 1].scatter(y_test, resid, alpha=0.6, s=20, color="#C44E52")
    axes[1, 1].axhline(0, color="r", ls="--")
    plt.tight_layout()
    return fig, pred, resid, stats_str


def prediction_table(df_fe, X_test, y_test, pred, resid):
    meta = df_fe.loc[X_test.index, ["title", "release_year"]].copy()
    meta["actual_USD_M"] = np.expm1(y_test) / 1e6
    meta["predicted_USD_M"] = np.expm1(pred) / 1e6
    meta["residual_log"] = resid
    meta["ratio_pred_over_actual"] = (meta["predicted_USD_M"] / meta["actual_USD_M"]).round(2)
    return {
        "under": meta.nlargest(8, "residual_log").round(2),
        "over": meta.nsmallest(8, "residual_log").round(2),
        "table": meta,
    }


def error_by_group(resid, X_test, y_test):
    grp_df = pd.DataFrame({
        "resid": resid,
        "in_collection": X_test["in_collection"],
        "budget_missing": X_test["budget_missing"],
        "actual_tercile": pd.qcut(y_test, 3, labels=["lowest third", "middle third",
                                                     "highest third"]),
    })
    out = {}
    for g in ["actual_tercile", "in_collection", "budget_missing"]:
        out[g] = grp_df.groupby(g, observed=True)["resid"].agg(
            n="count", bias="mean",
            rmse=lambda r: float(np.sqrt((r ** 2).mean()))).round(3)
    return out


def persist(final_pipe, final_table, cv_tbl, tuning_cmp, meta):
    joblib.dump(final_pipe, FINAL_MODEL_PATH)
    final_table.to_csv(DATA / "model_comparison_test.csv")
    cv_tbl.to_csv(DATA / "cross_validation_results.csv")
    tuning_cmp.to_csv(DATA / "tuning_comparison.csv")
    meta.to_csv(DATA / "test_predictions.csv", index=False)