"""Train/test split and the ColumnTransformer preprocessor (with IQRClipper and TargetEncoder)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from pipeline_config import NUM, CLIP, BIN_BASE, CAT, TE, RANDOM_STATE


class IQRClipper(BaseEstimator, TransformerMixin):
    """Caps values at Q1 - k*IQR and Q3 + k*IQR. Fences learned from training data only."""
    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(
            getattr(X, "columns", range(np.asarray(X).shape[1])), dtype=object)
        arr = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(arr, 25, axis=0), np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_, self.upper_ = q1 - self.k * iqr, q3 + self.k * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)


def make_target_encoder():
    import sklearn
    from sklearn.model_selection import KFold
    major_minor = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    if major_minor >= (1, 9):
        return TargetEncoder(target_type="continuous", smooth="auto",
                             cv=KFold(5, shuffle=True, random_state=RANDOM_STATE))
    return TargetEncoder(target_type="continuous", smooth="auto", cv=5,
                         random_state=RANDOM_STATE)


def make_preprocessor(high_card="te", BIN=None):
    """high_card in {'te', 'ohe', 'drop'}.

    `BIN` is the list of binary (multi-hot + flag) columns produced by
    pipeline_feature_engineering.build_features. Falls back to BIN_BASE
    if not supplied (only the static flags, no multi-hot genre/country).
    """
    if BIN is None:
        BIN = BIN_BASE
    num_plain = [c for c in NUM if c not in CLIP]
    parts = [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_plain),
        ("clip", Pipeline([("imp", SimpleImputer(strategy="median")),
                           ("clip", IQRClipper()), ("sc", StandardScaler())]), CLIP),
        ("bin", SimpleImputer(strategy="most_frequent"), BIN),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore",
                                                min_frequency=10,
                                                sparse_output=False))]), CAT),
    ]
    if high_card == "te":
        parts.append(("te", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("te", make_target_encoder()), ("sc", StandardScaler())]), TE))
    elif high_card == "ohe":
        parts.append(("ohe_hc", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                                  sparse_output=False))]), TE))
    return ColumnTransformer(parts, remainder="drop").set_output(transform="pandas")


def split_and_prepare(X, y, stratify_by, BIN=None):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify_by)
    prep = make_preprocessor("te", BIN=BIN)
    Xtr = prep.fit_transform(X_train, y_train)
    Xte = prep.transform(X_test)
    return Xtr, Xte, X_train, X_test, y_train, y_test, prep