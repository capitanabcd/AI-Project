"""Paths, constants, and column-group definitions used across the pipeline."""
from pathlib import Path

DATA = Path("data")
RAW = DATA / "raw"
DISCOVER_CSV = DATA / "discover_ids.csv"
MOVIES_CSV = DATA / "tmdb_movies_raw.csv"
WORKING_CSV = DATA / "tmdb_working_with_missing.csv"
PREPROCESSED_DEMO_CSV = DATA / "tmdb_preprocessed_demo.csv"
TRAIN_CSV = DATA / "train_processed.csv"
TEST_CSV = DATA / "test_processed.csv"
SELECTED_JSON = DATA / "selected_features.json"
FINAL_MODEL_PATH = DATA / "final_model.joblib"

TARGET = "revenue"
LOG_TARGET = "log_revenue"
RANDOM_STATE = 42

IDENTIFIERS = ["id", "imdb_id", "title"]
COLLECTION_ARTIFACTS = ["discover_year", "discover_page", "discover_rank"]
POST_RELEASE_LEAKAGE = ["vote_count", "vote_average", "popularity", "cast_size", "crew_size"]
NEAR_CONSTANT = ["status", "video", "adult"]
TEXT_COLS = ["overview", "tagline"]

NUMERIC_FEATURES = ["budget", "runtime", "n_genres", "n_prod_companies", "n_spoken_languages"]
BOOLEAN_FEATURES = ["in_collection", "has_homepage", "has_tagline"]
CATEGORICAL_FEATURES = [
    "original_language", "genres", "production_companies",
    "production_countries", "director", "top_cast",
]
DATE_FEATURES = ["release_year", "release_month", "release_dayofweek", "release_quarter"]

EXCLUDED = (
    IDENTIFIERS + COLLECTION_ARTIFACTS + POST_RELEASE_LEAKAGE
    + NEAR_CONSTANT + TEXT_COLS
)

# groups used later for feature engineering (cell 51)
NUM = ["log_budget", "runtime", "n_genres", "n_prod_companies", "n_spoken_languages",
       "n_countries", "release_year", "release_month", "release_dayofweek", "release_quarter"]
CLIP = ["runtime", "n_prod_companies"]
BIN_BASE = ["in_collection", "has_homepage", "has_tagline",
            "budget_missing", "is_summer_release", "is_holiday_release"]
CAT = ["original_language"]
TE = ["director", "lead_company", "lead_actor"]

PLOT_RC = {"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3}