"""Raw-data profiling: shapes, dtypes, missingness, memory, duplicates."""
import numpy as np
import pandas as pd

from pipeline_config import POST_RELEASE_LEAKAGE


def summary(df, today="2026-11-27"):
    """Return dict of high-level facts about the raw dataframe."""
    return {
        "shape": df.shape,
        "unique_ids": df["id"].nunique(),
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "per_year": df.groupby("discover_year").size(),
        "release_min": df["release_date"].min(),
        "release_max": df["release_date"].max(),
        "dated_after_today": int((df["release_date"] > pd.Timestamp(today)).sum()),
        "status_counts": df["status"].value_counts(),
        "revenue_gt0_per_year": df[df["revenue"] > 0].groupby("discover_year").size(),
        "zeros_share": (df[["budget", "revenue", "runtime"]] == 0).mean().round(3),
    }


def column_dtypes(df):
    """Split columns into numeric / boolean / datetime / categorical / text-id."""
    text_cols = ["overview", "tagline"]
    return {
        "numeric": df.select_dtypes(include="number").columns.tolist(),
        "boolean": df.select_dtypes(include="bool").columns.tolist(),
        "datetime": df.select_dtypes(include="datetime").columns.tolist(),
        "categorical": [c for c in df.select_dtypes(include="object").columns
                        if c not in text_cols + ["title", "imdb_id"]],
        "text_id": text_cols + ["title", "imdb_id"],
    }


def describe_all(df):
    """Return (numeric_desc, cat_desc) DataFrames for display."""
    groups = column_dtypes(df)
    num = df[groups["numeric"]].describe().T.round(2)
    cat = df[groups["categorical"] + groups["boolean"]].describe().T
    return num, cat


def categorical_cardinality(df):
    """Return dict with value-count tables for key categorical columns."""
    groups = column_dtypes(df)
    return {
        "nunique": df[groups["categorical"]].nunique().sort_values(ascending=False),
        "top_languages": df["original_language"].value_counts().head(10),
        "top_genres": df["genres"].dropna().str.split("|").explode().value_counts().head(10),
        "top_directors": df["director"].value_counts().head(10),
        "bool_freq": {c: df[c].value_counts(normalize=True).round(3).to_dict()
                      for c in groups["boolean"]},
    }


def memory_report(df):
    mem = df.memory_usage(deep=True)
    return {"total_kb": mem.sum() / 1024,
            "largest_kb": (mem.sort_values(ascending=False).head(8) / 1024).round(1)}


def missing_and_duplicates(df):
    return {
        "na": df.isna().sum().pipe(lambda s: s[s > 0]),
        "zeros": (df[["budget", "revenue", "runtime"]] == 0).sum(),
        "dup_rows": int(df.duplicated().sum()),
        "dup_ids": int(df["id"].duplicated().sum()),
        "dup_title_date": int(df.duplicated(subset=["title", "release_date"]).sum()),
    }


def leakage_guard(df):
    """Sanity check the feature/exclusion lists against the dataframe."""
    groups = {
        "numeric": ["budget", "runtime", "n_genres", "n_prod_companies", "n_spoken_languages"],
        "boolean": ["in_collection", "has_homepage", "has_tagline"],
        "categorical": ["original_language", "genres", "production_companies",
                        "production_countries", "director", "top_cast"],
    }
    used = sum(groups.values(), [])
    excluded = ["id", "imdb_id", "title", "discover_year", "discover_page", "discover_rank",
                "status", "video", "adult", "overview", "tagline"] + POST_RELEASE_LEAKAGE
    missing = [c for c in used + excluded + ["release_date", "revenue"] if c not in df.columns]
    return {
        "missing_cols": missing,
        "leaky_overlap": list(set(used) & set(excluded)),
        "near_constant": {c: df[c].unique()[:5].tolist() for c in ["status", "video", "adult"]},
    }