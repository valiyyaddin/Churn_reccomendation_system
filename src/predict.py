import joblib
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from src.preprocess import preprocess_single
from src.train import MODEL_PATH, ARTIFACTS_PATH


def load_model() -> tuple[XGBClassifier, dict]:
    model = joblib.load(MODEL_PATH)
    artifacts = joblib.load(ARTIFACTS_PATH)
    return model, artifacts


def predict_churn(customer_data: dict) -> dict:
    model, artifacts = load_model()
    X = preprocess_single(
        customer_data,
        encoders=artifacts["encoders"],
        scaler=artifacts["scaler"],
        feature_cols=artifacts["feature_cols"],
    )
    prob = model.predict_proba(X)[:, 1][0]
    label = int(prob >= 0.5)
    return {
        "churn_probability": round(float(prob), 4),
        "churn_prediction": label,
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    model, artifacts = load_model()
    from src.preprocess import clean_data, encode_features, scale_features, ID_COL

    ids = df[ID_COL].copy() if ID_COL in df.columns else None
    df_proc = clean_data(df.copy())
    df_proc, _ = encode_features(df_proc, encoders=artifacts["encoders"], fit=False)
    df_proc, _ = scale_features(df_proc, scaler=artifacts["scaler"], fit=False)
    X = df_proc[artifacts["feature_cols"]]

    probs = model.predict_proba(X)[:, 1]
    results = pd.DataFrame({
        "churn_probability": probs,
        "churn_prediction": (probs >= 0.5).astype(int),
    })
    if ids is not None:
        results.insert(0, ID_COL, ids.values)
    return results