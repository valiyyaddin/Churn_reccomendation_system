import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from src.preprocess import prepare_data

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "xgb_churn_model.joblib"
ARTIFACTS_PATH = MODEL_DIR / "artifacts.joblib"


def build_model(random_state: int = 42) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=random_state,
    )


def evaluate_model(
    model: XGBClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_prob),
        "f1": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }
    return metrics


def get_feature_importance(
    model: XGBClassifier, feature_cols: list[str]
) -> pd.DataFrame:
    importance = model.feature_importances_
    df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importance,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def train_pipeline(
    data_path: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    data = prepare_data(data_path, test_size=test_size, random_state=random_state)

    model = build_model(random_state=random_state)
    model.fit(data["X_train"], data["y_train"])

    metrics = evaluate_model(model, data["X_test"], data["y_test"])
    importance_df = get_feature_importance(model, data["feature_cols"])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump({
        "encoders": data["encoders"],
        "scaler": data["scaler"],
        "feature_cols": data["feature_cols"],
    }, ARTIFACTS_PATH)

    return {
        "model": model,
        "metrics": metrics,
        "feature_importance": importance_df,
        "artifacts": {
            "encoders": data["encoders"],
            "scaler": data["scaler"],
            "feature_cols": data["feature_cols"],
        },
    }