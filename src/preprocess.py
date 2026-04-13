import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pathlib import Path
from typing import Tuple, Optional

CATEGORICAL_COLS = ["Gender", "Subscription Type", "Contract Length"]
NUMERIC_COLS = ["Age", "Tenure", "Usage Frequency", "Support Calls",
                "Payment Delay", "Total Spend", "Last Interaction"]
TARGET_COL = "Churn"
ID_COL = "CustomerID"


def load_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[ID_COL], errors="ignore")
    df = df.dropna(subset=[TARGET_COL])
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
    return df


def encode_features(
    df: pd.DataFrame,
    encoders: Optional[dict[str, LabelEncoder]] = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    if encoders is None:
        encoders = {}
    df = df.copy()
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = le.transform(df[col].astype(str))
    return df, encoders


def scale_features(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, StandardScaler]:
    df = df.copy()
    cols = [c for c in NUMERIC_COLS if c in df.columns]
    if fit:
        scaler = StandardScaler()
        df[cols] = scaler.fit_transform(df[cols])
    else:
        df[cols] = scaler.transform(df[cols])
    return df, scaler


def prepare_data(
    path: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    df = load_data(path)
    df = clean_data(df)
    df, encoders = encode_features(df, fit=True)
    df, scaler = scale_features(df, fit=True)

    feature_cols = [c for c in df.columns if c != TARGET_COL]
    X = df[feature_cols]
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "encoders": encoders,
        "scaler": scaler,
    }


def preprocess_single(
    row: dict,
    encoders: dict[str, LabelEncoder],
    scaler: StandardScaler,
    feature_cols: list[str],
) -> pd.DataFrame:
    df = pd.DataFrame([row])
    df = df.drop(columns=[ID_COL], errors="ignore")
    df, _ = encode_features(df, encoders=encoders, fit=False)
    df, _ = scale_features(df, scaler=scaler, fit=False)
    return df[feature_cols]