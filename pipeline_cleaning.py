"""Missing-value handling, controlled injection, imputation, and deduplication."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from pipeline_config import TARGET, WORKING_CSV, DATA, RANDOM_STATE


def zeros_to_nan(df, cols=("budget", "revenue", "runtime")):
    out = df.copy()
    out[list(cols)] = out[list(cols)].replace(0, np.nan)
    return out


def missing_report(df):
    rep = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    return rep[rep["missing_count"] > 0].sort_values("missing_count", ascending=False)


def add_date_features(df):
    out = df.copy()
    out["release_year"] = out["release_date"].dt.year
    out["release_month"] = out["release_date"].dt.month
    out["release_dayofweek"] = out["release_date"].dt.dayofweek
    out["release_quarter"] = out["release_date"].dt.quarter
    return out


def drop_missing_target(df, target=TARGET):
    before = len(df)
    clean = df[df[target].notna()].copy().reset_index(drop=True)
    return clean, {"before": before, "after": len(clean), "removed": before - len(clean)}


def inject_missing(df, cols, rate=0.05, seed=RANDOM_STATE):
    """Adds a `budget_missing` flag, then randomly NaNs a fraction of the given columns."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["budget_missing"] = out["budget"].isna().astype(int)
    n = int(round(rate * len(out)))
    for c in cols:
        candidates = out.index[out[c].notna()]
        chosen = rng.choice(candidates, size=n, replace=False)
        out.loc[chosen, c] = np.nan
    return out, n


def impute(df, cols_median=("budget", "runtime", "n_prod_companies"),
           cols_mode=("release_month", "original_language"),
           cols_unknown=("director",)):
    out = df.copy()
    cols_median = list(cols_median)
    cols_mode = list(cols_mode)
    cols_unknown = list(cols_unknown)
    if cols_median:
        out[cols_median] = SimpleImputer(strategy="median").fit_transform(out[cols_median])
    if cols_mode:
        out[cols_mode] = SimpleImputer(strategy="most_frequent").fit_transform(out[cols_mode])
    if cols_unknown:
        out[cols_unknown] = SimpleImputer(strategy="constant",
                                          fill_value="Unknown").fit_transform(out[cols_unknown])
    return out


def deduplicate(df):
    n0 = len(df)
    out = df.drop_duplicates().drop_duplicates(subset="id").reset_index(drop=True)
    return out, {"before": n0, "after": len(out), "removed": n0 - len(out)}