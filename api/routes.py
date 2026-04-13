from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pathlib import Path

from db.database import get_db
from db.models import Product, Interaction
from api.schemas import (
    CustomerFeatures,
    ChurnPrediction,
    RecommendRequest,
    RecommendResponse,
    ProductOut,
    EventIn,
    EventOut,
    TrainResponse,
)
from src.predict import predict_churn
from src.reccomend import get_recommendations, get_product_recommendations
from src.train import train_pipeline, MODEL_PATH

DATA_PATH = Path("data/customer_churn_dataset-testing-master.csv")

router = APIRouter()


# ── Churn Prediction ─────────────────────────────────────────

@router.post("/predict-churn", response_model=ChurnPrediction)
def predict_churn_endpoint(features: CustomerFeatures):
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model not trained yet. POST /train first.")
    result = predict_churn(features.to_model_dict())
    return ChurnPrediction(**result)


# ── Recommendations ──────────────────────────────────────────

@router.post("/recommend", response_model=RecommendResponse)
def recommend_endpoint(req: RecommendRequest, db: Session = Depends(get_db)):
    rec = get_recommendations(req.churn_probability, req.to_customer_info())

    products = get_product_recommendations(
        risk_level=rec["risk_level"],
        db=db,
    )

    return RecommendResponse(
        churn_probability=rec["churn_probability"],
        risk_level=rec["risk_level"],
        strategies=rec["strategies"],
        context_tips=rec["context_tips"],
        recommended_products=products,
    )


# ── Products ─────────────────────────────────────────────────

@router.get("/products", response_model=list[ProductOut])
def list_products(skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    return db.query(Product).offset(skip).limit(limit).all()


# ── Events ───────────────────────────────────────────────────

@router.post("/event", response_model=EventOut)
def log_event(event: EventIn, db: Session = Depends(get_db)):
    db_event = Interaction(
        user_id=event.user_id,
        product_id=event.product_id,
        event_type=event.event_type,
    )
    db.add(db_event)
    db.commit()
    db.refresh(db_event)
    return db_event


@router.get("/events/{user_id}", response_model=list[EventOut])
def get_user_events(user_id: int, db: Session = Depends(get_db)):
    events = db.query(Interaction).filter(Interaction.user_id == user_id).all()
    return events


# ── Training ─────────────────────────────────────────────────

@router.post("/train", response_model=TrainResponse)
def train_model_endpoint():
    if not DATA_PATH.exists():
        raise HTTPException(status_code=404, detail=f"Training data not found at {DATA_PATH}")
    result = train_pipeline(DATA_PATH)
    metrics = result["metrics"]
    importance = result["feature_importance"].to_dict(orient="records")
    return TrainResponse(
        roc_auc=metrics["roc_auc"],
        f1=metrics["f1"],
        feature_importance=importance,
    )
