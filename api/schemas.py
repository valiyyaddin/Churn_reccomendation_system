from pydantic import BaseModel, Field
from datetime import datetime


# --- Churn Prediction ---

class CustomerFeatures(BaseModel):
    age: int = Field(..., ge=0, le=120)
    gender: str
    tenure: int = Field(..., ge=0)
    usage_frequency: int = Field(..., ge=0)
    support_calls: int = Field(..., ge=0)
    payment_delay: int = Field(..., ge=0)
    subscription_type: str
    contract_length: str
    total_spend: float = Field(..., ge=0)
    last_interaction: int = Field(..., ge=0)

    def to_model_dict(self) -> dict:
        return {
            "Age": self.age,
            "Gender": self.gender,
            "Tenure": self.tenure,
            "Usage Frequency": self.usage_frequency,
            "Support Calls": self.support_calls,
            "Payment Delay": self.payment_delay,
            "Subscription Type": self.subscription_type,
            "Contract Length": self.contract_length,
            "Total Spend": self.total_spend,
            "Last Interaction": self.last_interaction,
        }


class ChurnPrediction(BaseModel):
    churn_probability: float
    churn_prediction: int


# --- Recommendations ---

class RecommendRequest(BaseModel):
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    age: int | None = None
    gender: str | None = None
    support_calls: int | None = None
    payment_delay: int | None = None
    last_interaction: int | None = None

    def to_customer_info(self) -> dict:
        info = {}
        if self.support_calls is not None:
            info["Support Calls"] = self.support_calls
        if self.payment_delay is not None:
            info["Payment Delay"] = self.payment_delay
        if self.last_interaction is not None:
            info["Last Interaction"] = self.last_interaction
        return info


class Strategy(BaseModel):
    action: str
    detail: str


class RecommendResponse(BaseModel):
    churn_probability: float
    risk_level: str
    strategies: list[Strategy]
    context_tips: list[str]
    recommended_products: list[dict] = []


# --- Products ---

class ProductOut(BaseModel):
    id: int
    name: str
    category: str
    price: float
    description: str

    class Config:
        from_attributes = True


# --- Events ---

class EventIn(BaseModel):
    user_id: int
    product_id: int
    event_type: str = Field(..., pattern=r"^(click|purchase|view)$")


class EventOut(BaseModel):
    id: int
    user_id: int
    product_id: int
    event_type: str
    timestamp: datetime

    class Config:
        from_attributes = True


# --- Training ---

class TrainResponse(BaseModel):
    roc_auc: float
    f1: float
    feature_importance: list[dict]
