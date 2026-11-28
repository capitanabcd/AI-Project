"""EDA plots and summary statistics. Functions return figures so notebooks can display them."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import PowerTransformer

from pipeline_config import PLOT_RC

EDA_COLS = ["revenue", "budget", "runtime", "n_prod_companies", "vote_count", "popularity"]


def _apply_rc():
    plt.rcParams.update(PLOT_RC)


def histograms(df, cols=EDA_COLS):
    _apply_rc()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(axes.ravel(), cols):
        ax.hist(df[c].dropna(), bins=40, color="#4C72B0", edgecolor="white")
        ax.set_title(f"Distribution of {c}"); ax.set_xlabel(c); ax.set_ylabel("number of films")
    plt.tight_layout()
    return fig, df[cols].describe().T.round(2)


def boxplots(df, cols=EDA_COLS):
    _apply_rc()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(axes.ravel(), cols):
        ax.boxplot(df[c].dropna(), vert=False, patch_artist=True,
                   boxprops=dict(facecolor="#9ecae1"),
                   flierprops=dict(marker="o", markersize=3, alpha=0.5))
        ax.set_title(f"Box plot of {c}"); ax.set_xlabel(c)
    plt.tight_layout()
    return fig


def bivariate(df):
    _apply_rc()
    pair = df[["budget", "revenue"]].dropna()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].scatter(pair["budget"], pair["revenue"], alpha=0.5, s=18, color="#4C72B0")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_title("Budget vs revenue (log-log)")
    axes[1].scatter(df["runtime"], df["revenue"], alpha=0.5, s=18, color="#55A868")
    axes[1].set_yscale("log"); axes[1].set_title("Runtime vs revenue")
    axes[2].scatter(df["vote_count"], df["revenue"], alpha=0.5, s=18, color="#C44E52")
    axes[2].set_xscale("log"); axes[2].set_yscale("log")
    axes[2].set_title("Vote count vs revenue (context only)")
    plt.tight_layout()
    spearman = {c: (lambda d: (d[c].corr(d["revenue"], method="spearman"), len(d)))(
        df[[c, "revenue"]].dropna()) for c in ["budget", "runtime", "vote_count"]}
    return fig, spearman


def group_eda(df):
    _apply_rc()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    # (a) genre
    g = df.assign(genre=df["genres"].fillna("").str.split("|")).explode("genre")
    g = g[g["genre"] != ""]
    gstat = g.groupby("genre")["revenue"].agg(["median", "count"])
    gstat = gstat[gstat["count"] >= 15].sort_values("median")
    axes[0, 0].barh(gstat.index, gstat["median"] / 1e6, color="#4C72B0")
    axes[0, 0].set_title("Median revenue by genre")
    # (b) month
    m = df.groupby("release_month")["revenue"].median() / 1e6
    axes[0, 1].bar(m.index, m.values, color="#55A868")
    axes[0, 1].set_xticks(range(1, 13)); axes[0, 1].set_title("Median revenue by month")
    # (c) collection
    f = df.groupby("in_collection")["revenue"].agg(["median", "count"])
    axes[1, 0].bar(["standalone", "collection"],
                   f["median"].reindex([False, True]) / 1e6, color=["#C44E52", "#8172B2"])
    axes[1, 0].set_title("Median revenue: franchise vs standalone")
    # (d) language
    top = df["original_language"].value_counts().head(6).index
    lang = df["original_language"].where(df["original_language"].isin(top), "other")
    l = df.groupby(lang)["revenue"].agg(["median", "count"]).sort_values("median")
    axes[1, 1].barh(l.index, l["median"] / 1e6, color="#CCB974")
    axes[1, 1].set_title("Median revenue by original language")
    plt.tight_layout()
    return fig


def correlation_heatmap(df):
    _apply_rc()
    cols = ["revenue", "budget", "runtime", "n_genres", "n_prod_companies",
            "n_spoken_languages", "release_year", "release_month",
            "in_collection", "has_homepage", "has_tagline",
            "vote_count", "popularity", "vote_average"]
    corr = df[cols].astype(float).corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=60, ha="right")
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
    ax.grid(False)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    return fig, corr


def group_summaries(df, lang):
    return {
        "by_franchise": df.groupby("in_collection")["revenue"]
                          .agg(["count", "mean", "median", "std"]).round(0),
        "by_quarter": df.groupby("release_quarter")["revenue"]
                        .agg(["count", "mean", "median", "std"]).round(0),
        "budget_known_by_lang": df["budget"].notna().groupby(lang).mean().round(3).to_frame(),
    }


def skewness_table(df):
    cols = ["revenue", "budget", "runtime", "popularity", "vote_count", "vote_average",
            "n_genres", "n_prod_companies", "n_spoken_languages",
            "release_year", "release_month", "release_dayofweek"]

    def label(v):
        a = abs(v)
        if a < 0.5:
            return "approximately symmetric"
        side = "positive (right)" if v > 0 else "negative (left)"
        return ("moderately " if a < 1 else "highly ") + side

    sk = df[cols].skew().sort_values(ascending=False)
    return pd.DataFrame({"skewness": sk.round(2), "direction": sk.map(label)})


def transform_comparison(df):
    cands = [c for c in ["revenue", "budget", "n_prod_companies", "runtime"]
             if abs(df[c].skew()) > 0.5]
    rows = []
    for c in cands:
        x = df[c].dropna()
        rows.append({
            "feature": c,
            "raw": x.skew(),
            "sqrt": np.sqrt(x).skew(),
            "log1p": np.log1p(x).skew(),
            "yeo-johnson": pd.Series(
                PowerTransformer(method="yeo-johnson")
                .fit_transform(x.to_frame()).ravel()).skew(),
        })
    return pd.DataFrame(rows).set_index("feature").round(2)


def log_transform_plots(df):
    _apply_rc()
    out = df.copy()
    out["log_revenue"] = np.log1p(out["revenue"])
    out["log_budget"] = np.log1p(out["budget"])
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (col, title) in zip(axes.ravel(), [("revenue", "revenue (raw)"),
                                              ("log_revenue", "log1p(revenue)"),
                                              ("budget", "budget (raw)"),
                                              ("log_budget", "log1p(budget)")]):
        ax.hist(out[col].dropna(), bins=40, color="#4C72B0", edgecolor="white")
        ax.set_title(f"{title}   skew = {out[col].skew():.2f}")
    plt.tight_layout()
    return fig, out


def iqr_report(df, cols):
    rows = []
    for c in cols:
        x = df[c].dropna()
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        below, above = int((x < lo).sum()), int((x > hi).sum())
        rows.append({"feature": c, "Q1": q1, "Q3": q3, "IQR": iqr,
                     "lower_fence": lo, "upper_fence": hi,
                     "n_below": below, "n_above": above,
                     "pct_outliers": round(100 * (below + above) / len(x), 1)})
    return pd.DataFrame(rows).set_index("feature")


def outlier_extremes(df):
    show = ["title", "release_year", "budget", "revenue", "runtime", "n_prod_companies"]
    return {
        "top_revenue": df.nlargest(10, "revenue")[show],
        "top_budget": df.nlargest(10, "budget")[show],
        "shortest": df.nsmallest(5, "runtime")[show],
        "longest": df.nlargest(5, "runtime")[show],
    }


def cap_and_compare(df_with_logs, iqr_before):
    out = df_with_logs.copy()
    fences = iqr_before.loc[["runtime", "n_prod_companies"], ["lower_fence", "upper_fence"]]
    for c in ["runtime", "n_prod_companies"]:
        out[c + "_capped"] = out[c].clip(
            lower=fences.loc[c, "lower_fence"], upper=fences.loc[c, "upper_fence"])
    cmp_cols = ["revenue", "log_revenue", "budget", "log_budget",
                "runtime", "runtime_capped", "n_prod_companies", "n_prod_companies_capped"]
    return out, iqr_report(out, cmp_cols)