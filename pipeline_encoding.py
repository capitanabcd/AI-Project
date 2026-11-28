"""Encoding (booleans, multi-hot, top-category one-hot) and scaling."""
import pandas as pd
from sklearn.preprocessing import StandardScaler

from pipeline_config import DATA, TARGET, BOOLEAN_FEATURES

SCALE_COLS = ["budget", "runtime", "n_genres", "n_prod_companies", "n_spoken_languages",
              "release_year", "release_month", "release_dayofweek", "release_quarter"]


def encode(df):
    """Return (encoded_df, info_dict)."""
    out = df.copy()
    info = {}

    out[BOOLEAN_FEATURES] = out[BOOLEAN_FEATURES].astype(int)

    genre_dummies = (out["genres"].fillna("").str.get_dummies(sep="|")
                     .add_prefix("genre_"))
    genre_dummies = genre_dummies.loc[:, [c for c in genre_dummies.columns if c != "genre_"]]

    country_dummies = out["production_countries"].fillna("").str.get_dummies(sep="|")
    top_countries = country_dummies.sum().sort_values(ascending=False).head(5).index
    country_dummies = country_dummies[top_countries].add_prefix("country_")

    top_langs = out["original_language"].value_counts().head(8).index
    out["original_language_grp"] = out["original_language"].where(
        out["original_language"].isin(top_langs), "other")
    lang_dummies = pd.get_dummies(out["original_language_grp"], prefix="lang", dtype=int)

    out = pd.concat([out, genre_dummies, country_dummies, lang_dummies], axis=1)

    info.update({
        "genre_cols": genre_dummies.shape[1],
        "country_cols": country_dummies.shape[1],
        "lang_cols": lang_dummies.shape[1],
        "top_countries": list(top_countries),
        "top_langs": list(top_langs),
        "high_card": {c: out[c].nunique() for c in
                      ["director", "production_companies", "top_cast"]},
    })
    return out, info


def scale(df, cols=SCALE_COLS):
    scaler = StandardScaler()
    out = df.copy()
    out[cols] = scaler.fit_transform(df[cols])
    return out, scaler


def save_demo(df, path=DATA / "tmdb_preprocessed_demo.csv"):
    genre = [c for c in df.columns if c.startswith("genre_")]
    country = [c for c in df.columns if c.startswith("country_")]
    lang = [c for c in df.columns if c.startswith("lang_")]
    cols = genre + country + lang + SCALE_COLS + BOOLEAN_FEATURES + ["budget_missing", TARGET]
    df[cols].to_csv(path, index=False)
    return cols