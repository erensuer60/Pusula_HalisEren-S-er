from typing import List
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import CountVectorizer
import joblib
import os

from .utils import split_listlike, normalize_gender, normalize_blood_type, normalize_nationality

LIST_COLS = ["KronikHastalik", "Alerji", "Tanilar", "UygulamaYerleri"]
NUMERIC_COLS = ["Yas", "UygulamaSuresi"]
CAT_COLS = ["Cinsiyet", "KanGrubu", "Uyruk", "Bolum", "TedaviAdi"]
TARGET_COL = "TedaviSuresi"

class ListJoiner(BaseEstimator, TransformerMixin):
    def __init__(self, cols: List[str]):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            if c in X.columns:
                X[c] = X[c].apply(lambda x: " ".join(split_listlike(x)) if pd.notna(x) else "")
        if len(self.cols) == 1:
            c = self.cols[0]
            return X[c]  
        return X[self.cols]  


class BasicCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "Cinsiyet" in X.columns and X["Cinsiyet"].notna().any():
            X["Cinsiyet"] = X["Cinsiyet"].map(normalize_gender)
        if "KanGrubu" in X.columns and X["KanGrubu"].notna().any():
            X["KanGrubu"] = X["KanGrubu"].map(normalize_blood_type)
        if "Uyruk" in X.columns and X["Uyruk"].notna().any():
            X["Uyruk"] = X["Uyruk"].map(normalize_nationality)

        for c in NUMERIC_COLS + [TARGET_COL]:
            if c in X.columns:
                X[c] = pd.to_numeric(X[c], errors="coerce")

        for c in LIST_COLS:
            if c in X.columns:
                X[f"{c}_count"] = X[c].apply(lambda s: len(split_listlike(s)) if pd.notna(s) else 0)

        if "UygulamaSuresi" in X.columns:
            X["UygulamaSuresi"] = (
                X["UygulamaSuresi"]
                .astype(str)
                .str.extract(r"(\d+)")[0]
                .astype(float)
            )
        return X

def build_preprocess_pipeline(X: pd.DataFrame, max_tokens_per_listcol: int = 25) -> Pipeline:
    list_cols_nonempty = [c for c in LIST_COLS if c in X.columns and X[c].notna().any()]
    list_count_cols = [f"{c}_count" for c in list_cols_nonempty]
    numeric_cols_nonempty = [c for c in NUMERIC_COLS if c in X.columns and X[c].notna().any()]
    cat_cols_nonempty = [c for c in CAT_COLS if c in X.columns and X[c].notna().any()]

    transformers = []

    if cat_cols_nonempty:
        cat_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        transformers.append(("cat", cat_pipe, cat_cols_nonempty))

    if numeric_cols_nonempty or list_count_cols:
        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ])
        transformers.append(("num", num_pipe, numeric_cols_nonempty + list_count_cols))

    for c in list_cols_nonempty:
        list_step = Pipeline([
            ("join", ListJoiner([c])),
            ("vect", CountVectorizer(max_features=max_tokens_per_listcol))
        ])
        transformers.append((f"{c}_vect", list_step, [c]))

    pre = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)
    pipe = Pipeline([("clean", BasicCleaner()), ("features", pre)])
    return pipe

def fit_transform_and_export(df: pd.DataFrame, output_path: str, pipeline_path: str = None) -> pd.DataFrame:
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in DataFrame.")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X = X.dropna(axis=1, how='all')

    pipe = build_preprocess_pipeline(X)

    X_proc = pipe.fit_transform(X, y)

    if hasattr(X_proc, "toarray"):
        X_proc_df = pd.DataFrame(X_proc.toarray())
    else:
        X_proc_df = pd.DataFrame(X_proc)

    out = pd.concat([X_proc_df, y.reset_index(drop=True)], axis=1)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if output_path.endswith(".parquet"):
        out.to_parquet(output_path, index=False)
    else:
        out.to_csv(output_path, index=False)

    if pipeline_path:
        os.makedirs(os.path.dirname(pipeline_path), exist_ok=True)
        joblib.dump(pipe, pipeline_path)

    return out
