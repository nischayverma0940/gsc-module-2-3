from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def to_dataframe(X: List[Dict[str, Any]]) -> pd.DataFrame:
    if not X:
        raise ValueError("X is empty.")
    return pd.DataFrame(X)


def validate_lengths(df: pd.DataFrame, y: List[Any]) -> None:
    if len(df) != len(y):
        raise ValueError("Length mismatch: X rows must equal Y length.")


def ensure_columns_exist(df: pd.DataFrame, columns: List[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Columns not found: {missing}")


def is_categorical_series(series: pd.Series) -> bool:
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_categorical_dtype(series):
        return True
    if pd.api.types.is_bool_dtype(series):
        return True
    if pd.api.types.is_integer_dtype(series) and series.nunique(dropna=True) <= 20:
        return True
    return False


def select_categorical_columns(df: pd.DataFrame, columns: List[str]) -> List[str]:
    return [col for col in columns if is_categorical_series(df[col])]


def encode_mixed_features(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )

    encoded = transformer.fit_transform(df)
    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()
    return encoded, df.columns.tolist()


def mutual_info_scores(df: pd.DataFrame, y: List[Any]) -> Dict[str, float]:
    work_df = df.copy()
    for col in work_df.columns:
        if not pd.api.types.is_numeric_dtype(work_df[col]):
            work_df[col] = work_df[col].astype("category").cat.codes
        work_df[col] = work_df[col].fillna(-1)

    arr = work_df.values
    discrete_mask = [not pd.api.types.is_float_dtype(work_df[col]) for col in work_df.columns]
    scores = mutual_info_classif(arr, y, discrete_features=discrete_mask, random_state=42)
    return {feature: float(score) for feature, score in zip(work_df.columns, scores)}


def normalized_abs_corr(series: pd.Series, y: pd.Series) -> float:
    encoded = series
    if not pd.api.types.is_numeric_dtype(series):
        encoded = series.astype("category").cat.codes
    encoded = encoded.fillna(-1)
    y_numeric = y if pd.api.types.is_numeric_dtype(y) else y.astype("category").cat.codes
    corr = encoded.corr(y_numeric)
    if pd.isna(corr):
        return 0.0
    return float(min(1.0, abs(corr)))


def group_imbalance(series: pd.Series) -> float:
    counts = series.fillna("MISSING").value_counts(normalize=True)
    if counts.empty:
        return 0.0
    ideal = 1.0 / len(counts)
    return float(min(1.0, np.abs(counts - ideal).sum() / 2.0))


def missing_gap(series: pd.Series, y: pd.Series) -> float:
    miss = series.isna().astype(int)
    if miss.sum() == 0:
        return 0.0
    y_num = y if pd.api.types.is_numeric_dtype(y) else y.astype("category").cat.codes
    classes = y_num.unique()
    if len(classes) < 2:
        return 0.0
    class_rates = []
    for cls in classes:
        mask = y_num == cls
        if mask.sum() == 0:
            continue
        class_rates.append(float(miss[mask].mean()))
    if not class_rates:
        return 0.0
    return float(min(1.0, max(class_rates) - min(class_rates)))
