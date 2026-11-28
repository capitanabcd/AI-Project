"""Build the final feature matrix (X) and target (y) with feature group lists."""
import numpy as np
import pandas as pd

from pipeline_config import (
    NUM, CLIP, BIN_BASE, CAT, TE, POST_RELEASE_LEAKAGE, IDENTIFIERS,
    COLLECTION_ARTIFACTS, NEAR_CONSTANT, TEXT_COLS, LOG_TARGET,
)


def build_features(df_work):
    df = df_work.copy()
    rd = df["release_date"]

    df["is_summer_release"] = rd.dt.month.isin([5, 6, 7]).astype(float).where(rd.notna())
    df["is_holiday_release"] = rd.dt.month.isin([11, 12]).astype(float).where(rd.notna())
    df["log_budget"] = np.log1p(df["budget"])
    pc = df["production_countries"].fillna("")
    df["n_countries"] = np.where(pc == "", 0, pc.str.count(r"\|") + 1)
    df["lead_company"] = (df["production_companies"].fillna("").str.split("|").str[0]
                          .replace("", np.nan))
    df["lead_actor"] = (df["top_cast"].fillna("").str.split("|").str[0]
                        .replace("", np.nan))

    genre_mh = df["genres"].fillna("").str.get_dummies(sep="|").add_prefix("genre_")
    genre_mh = genre_mh.drop(columns=["genre_"], errors="ignore")
    country_mh = df["production_countries"].fillna("").str.get_dummies(sep="|")
    country_mh = country_mh[country_mh.sum().sort_values(ascending=False)
                            .head(5).index].add_prefix("country_")

    df = pd.concat([df, genre_mh, country_mh], axis=1)
    df[LOG_TARGET] = np.log1p(df["revenue"])

    BIN = BIN_BASE + genre_mh.columns.tolist() + country_mh.columns.tolist()
    ALL_FEATURES = NUM + BIN + CAT + TE
    df[BIN] = df[BIN].astype(float)

    forbidden = set(POST_RELEASE_LEAKAGE + IDENTIFIERS + COLLECTION_ARTIFACTS
                    + NEAR_CONSTANT + TEXT_COLS + ["revenue", LOG_TARGET])

    info = {
        "feature_groups": {"NUM": NUM, "CLIP": CLIP, "BIN": BIN, "CAT": CAT, "TE": TE},
        "forbidden_in_features": sorted(set(ALL_FEATURES) & forbidden),
        "target_missing": int(df[LOG_TARGET].isna().sum()),
        "n_features": {"numeric": len(NUM), "binary": len(BIN),
                       "genres": len(genre_mh.columns),
                       "countries": len(country_mh.columns),
                       "categorical": len(CAT), "high_card": len(TE)},
    }

    return df, df[ALL_FEATURES], df[LOG_TARGET], BIN, ALL_FEATURES, info