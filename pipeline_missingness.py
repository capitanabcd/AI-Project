"""Missingness analysis and budget_missing-flag experiments."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate

from pipeline_config import PLOT_RC, RANDOM_STATE


def build_flags(df_all):
    d = df_all.copy()
    d["budget_missing"] = d["budget"].isna()
    d["revenue_missing"] = d["revenue"].isna()
    d["is_english"] = d["original_language"].eq("en")
    return d


def make_figure(ma):
    plt.rcParams.update(PLOT_RC)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    cols = ["budget", "revenue", "runtime", "director", "tagline", "overview"]
    m = ma.sort_values("release_year")[cols].isna().to_numpy().astype(int)
    axes[0].imshow(m, aspect="auto", cmap="Greys", interpolation="nearest")
    axes[0].set_xticks(range(len(cols)))
    axes[0].set_xticklabels(cols, rotation=45, ha="right")
    axes[0].set_title("Missingness matrix")
    axes[0].grid(False)

    ry = ma.groupby("release_year")[["budget_missing", "revenue_missing"]].mean() * 100
    ry.plot(ax=axes[1], marker="o")
    axes[1].set_title("% missing by year"); axes[1].set_ylabel("%")

    lang_grp = np.where(ma["is_english"], "English", "non-English")
    vq = pd.qcut(ma["vote_count"], 4,
                 labels=["Q1 (fewest votes)", "Q2", "Q3", "Q4 (most votes)"])
    rates = pd.concat([
        ma.groupby(lang_grp)["budget_missing"].mean(),
        ma.groupby(vq, observed=True)["budget_missing"].mean(),
    ]) * 100
    rates.plot.barh(ax=axes[2], color="#C44E52")
    axes[2].set_title("% of budgets missing by group")
    plt.tight_layout()
    return fig


def chi2_tests(ma):
    out = {}
    for label, other in [
        ("language (English/not)", ma["is_english"]),
        ("release year", ma["release_year"]),
        ("revenue missing", ma["revenue_missing"]),
        ("part of a collection", ma["in_collection"]),
    ]:
        tab = pd.crosstab(ma["budget_missing"], other)
        chi2, p, dof, _ = stats.chi2_contingency(tab)
        out[label] = {"chi2": chi2, "dof": dof, "p": p,
                      "dependent": p < 0.05}
    return out


def mann_whitney(ma, cols=("runtime", "vote_count", "popularity")):
    out = {}
    for c in cols:
        a = ma.loc[ma["budget_missing"], c].dropna()
        b = ma.loc[~ma["budget_missing"], c].dropna()
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        out[c] = {"median_missing": a.median(), "median_known": b.median(), "p": p,
                  "different": p < 0.05}
    return out


def revenue_by_budget_status(df_work):
    grp = np.where(
        df_work["budget_missing"] == 1, "originally unknown (real)",
        np.where(df_work["budget"].isna(), "injected (random, 5%)", "observed"))
    return df_work.groupby(grp)["revenue"].agg(["count", "median"]).round(0)


def flag_effect(Xtr, y_train, flag="bin__budget_missing"):
    cv = KFold(5, shuffle=True, random_state=RANDOM_STATE)
    with_flag = cross_validate(Ridge(alpha=1.0), Xtr, y_train, cv=cv,
                               scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
    without = cross_validate(Ridge(alpha=1.0), Xtr.drop(columns=[flag]), y_train, cv=cv,
                             scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"})
    return pd.DataFrame({
        "CV R2 (mean)": [without["test_r2"].mean(), with_flag["test_r2"].mean()],
        "CV R2 (std)": [without["test_r2"].std(), with_flag["test_r2"].std()],
        "CV RMSE (log)": [-without["test_rmse"].mean(), -with_flag["test_rmse"].mean()],
    }, index=["WITHOUT budget_missing", "WITH budget_missing"]).round(4)