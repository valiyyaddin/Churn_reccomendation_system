from typing import Any
from sqlalchemy.orm import Session

RISK_THRESHOLDS = {"high": 0.7, "medium": 0.4}

RETENTION_STRATEGIES: dict[str, list[dict[str, str]]] = {
    "high": [
        {"action": "personal_outreach", "detail": "Assign a dedicated account manager for personal follow-up."},
        {"action": "discount_offer", "detail": "Offer a 20-30% loyalty discount on next renewal."},
        {"action": "service_upgrade", "detail": "Provide a complimentary upgrade to the next subscription tier."},
        {"action": "feedback_call", "detail": "Schedule a call to address pain points directly."},
    ],
    "medium": [
        {"action": "email_campaign", "detail": "Send a targeted re-engagement email series."},
        {"action": "small_incentive", "detail": "Offer a 10% discount or bonus feature trial."},
        {"action": "survey", "detail": "Send a satisfaction survey to identify issues early."},
    ],
    "low": [
        {"action": "loyalty_program", "detail": "Enroll in the loyalty rewards program."},
        {"action": "newsletter", "detail": "Keep engaged with product updates and tips."},
    ],
}

# Product categories to suggest per risk level
PRODUCT_CATEGORIES_BY_RISK: dict[str, list[str]] = {
    "high": ["Voucher", "Premium"],       # discounts / retention
    "medium": ["Fitness", "Accessories"],  # engagement
    "low": ["Electronics", "Premium"],     # upsell
}


def classify_risk(churn_probability: float) -> str:
    if churn_probability >= RISK_THRESHOLDS["high"]:
        return "high"
    if churn_probability >= RISK_THRESHOLDS["medium"]:
        return "medium"
    return "low"


def get_recommendations(churn_probability: float, customer_info: dict | None = None) -> dict[str, Any]:
    risk = classify_risk(churn_probability)
    strategies = RETENTION_STRATEGIES[risk]

    context_tips = []
    if customer_info:
        if customer_info.get("Support Calls", 0) >= 5:
            context_tips.append("High support usage — prioritise resolving open tickets.")
        if customer_info.get("Payment Delay", 0) >= 20:
            context_tips.append("Frequent payment delays — consider flexible billing options.")
        if customer_info.get("Last Interaction", 0) >= 15:
            context_tips.append("Low recent engagement — trigger a re-activation campaign.")

    return {
        "churn_probability": round(churn_probability, 4),
        "risk_level": risk,
        "strategies": strategies,
        "context_tips": context_tips,
    }


def get_product_recommendations(
    risk_level: str,
    db: Session,
    limit: int = 5,
) -> list[dict]:
    from db.models import Product
    categories = PRODUCT_CATEGORIES_BY_RISK.get(risk_level, [])
    if not categories:
        return []
    products = (
        db.query(Product)
        .filter(Product.category.in_(categories))
        .limit(limit)
        .all()
    )
    return [
        {"id": p.id, "name": p.name, "category": p.category, "price": p.price}
        for p in products
    ]