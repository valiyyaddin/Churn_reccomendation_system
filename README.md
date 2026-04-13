# SmartShop AI — Churn Recommendation System

An AI-powered customer retention platform for e-commerce.  
It predicts the probability that a customer will churn and automatically surfaces targeted **retention strategies** and **product recommendations** to help keep them engaged.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [Setup](#setup)
4. [Data Expectations](#data-expectations)
5. [Training the Model](#training-the-model)
6. [Running the Application](#running-the-application)
7. [API Reference & Usage Examples](#api-reference--usage-examples)
8. [Frontend (Streamlit)](#frontend-streamlit)
9. [Outputs](#outputs)
10. [Reproducibility](#reproducibility)
11. [License](#license)

---

## Project Overview

Customer churn is one of the most costly problems in e-commerce.  
**SmartShop AI** solves this by:

- **Predicting churn** — An XGBoost classifier scores each customer with a churn probability (0–1).
- **Classifying risk** — Customers are bucketed into *high*, *medium*, or *low* risk tiers.
- **Recommending actions** — Each risk tier triggers a set of retention strategies (personalised outreach, discounts, loyalty programs, etc.) plus context-specific tips derived from the customer's behaviour.
- **Recommending products** — Risk-appropriate products are surfaced from the product catalogue to drive re-engagement.

The system is served through a **FastAPI** REST backend and an interactive **Streamlit** frontend.

---

## Repository Structure

```
.
├── main.py                  # FastAPI application entry point
├── requirements.txt         # Python dependencies
│
├── api/
│   ├── routes.py            # All API route handlers
│   └── schemas.py           # Pydantic request/response models
│
├── src/
│   ├── preprocess.py        # Data cleaning, encoding, scaling
│   ├── train.py             # Model training pipeline (XGBoost)
│   ├── predict.py           # Single & batch churn inference
│   └── reccomend.py         # Retention strategy & product recommendation logic
│
├── db/
│   ├── database.py          # SQLAlchemy engine, session, Base
│   └── models.py            # ORM models: User, Product, Interaction
│
├── scripts/
│   ├── train_model.py       # CLI script to train the model offline
│   └── seed_db.py           # CLI script to seed the SQLite database
│
├── frontend/
│   └── app.py               # Streamlit UI
│
└── data/
    ├── customer_churn_dataset-testing-master.csv  # Customer dataset (train/test)
    └── products.csv                               # Product catalogue
```

---

## Setup

### Prerequisites

- **Python 3.10+** (the code uses union-type syntax: `str | Path`, `list[str]`, etc.)
- A virtual environment is strongly recommended.

### 1 — Create and activate a virtual environment

```bash
# Using venv
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows

# Or using conda
conda create -n smartshop python=3.11 -y
conda activate smartshop
```

### 2 — Install dependencies

```bash
pip install -r requirements.txt
```

All required packages are pinned with minimum versions in `requirements.txt`:

| Package | Purpose |
|---|---|
| `pandas`, `numpy` | Data manipulation |
| `scikit-learn` | Preprocessing, metrics |
| `xgboost` | Churn classifier |
| `joblib` | Model serialisation |
| `fastapi`, `uvicorn` | REST API |
| `sqlalchemy` | SQLite ORM |
| `streamlit` | Web UI |
| `requests` | Frontend → API calls |
| `pydantic` | Schema validation |

---

## Data Expectations

### Customer dataset

Place the customer CSV at:

```
data/customer_churn_dataset-testing-master.csv
```

Expected columns (order does not matter; header names are stripped of whitespace):

| Column | Type | Description |
|---|---|---|
| `CustomerID` | int | Unique customer identifier |
| `Age` | int | Customer age |
| `Gender` | str | `Male` or `Female` |
| `Tenure` | int | Months as a customer |
| `Usage Frequency` | int | Sessions per period |
| `Support Calls` | int | Number of support contacts |
| `Payment Delay` | int | Days of payment delay |
| `Subscription Type` | str | `Basic`, `Standard`, or `Premium` |
| `Contract Length` | str | `Monthly`, `Quarterly`, or `Annual` |
| `Total Spend` | float | Cumulative spend |
| `Last Interaction` | int | Days since last interaction |
| `Churn` | int | Target label — `1` (churned) or `0` (retained) |

### Product catalogue

Place the product CSV at:

```
data/products.csv
```

Expected columns: `ProductID`, `Name`, `Category`, `Price`, `Description`.  
Categories used by the recommendation engine: `Voucher`, `Premium`, `Fitness`, `Accessories`, `Electronics`.

---

## Training the Model

### Option A — CLI script (recommended for first-time setup)

```bash
python scripts/train_model.py
```

This prints ROC-AUC, F1 score, confusion matrix, and feature importances, then saves artefacts to `models/`.

### Option B — API endpoint

With the backend running (see below), trigger training via HTTP:

```bash
curl -X POST http://127.0.0.1:8000/train
```

Response:

```json
{
  "roc_auc": 0.9821,
  "f1": 0.9134,
  "feature_importance": [
    {"feature": "Tenure", "importance": 0.31},
    ...
  ]
}
```

### Model artefacts

After training the following files are created (excluded from version control via `.gitignore`):

```
models/
├── xgb_churn_model.joblib   # Trained XGBoost classifier
└── artifacts.joblib         # Label encoders, StandardScaler, feature list
```

---

## Running the Application

### 1 — Seed the database

Run once to populate `db/smartshop.db` with products and the first 100 customers from the dataset:

```bash
python scripts/seed_db.py
```

### 2 — Start the FastAPI backend

```bash
uvicorn main:app --reload
```

The API is available at <http://127.0.0.1:8000>.  
Interactive Swagger docs: <http://127.0.0.1:8000/docs>

### 3 — Start the Streamlit frontend

In a second terminal (with the same virtual environment active):

```bash
streamlit run frontend/app.py
```

The UI is available at <http://localhost:8501>.

---

## API Reference & Usage Examples

### Health check

```bash
curl http://127.0.0.1:8000/health
# {"status": "ok"}
```

### Predict churn

```bash
curl -X POST http://127.0.0.1:8000/predict-churn \
  -H "Content-Type: application/json" \
  -d '{
    "age": 42,
    "gender": "Male",
    "tenure": 6,
    "usage_frequency": 5,
    "support_calls": 8,
    "payment_delay": 25,
    "subscription_type": "Basic",
    "contract_length": "Monthly",
    "total_spend": 300.0,
    "last_interaction": 20
  }'
```

Response:

```json
{"churn_probability": 0.8741, "churn_prediction": 1}
```

> **Note:** The model must be trained before calling this endpoint.  
> If not trained, the API returns `503 Model not trained yet. POST /train first.`

### Get retention recommendations

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "churn_probability": 0.87,
    "support_calls": 8,
    "payment_delay": 25,
    "last_interaction": 20
  }'
```

Response includes `risk_level`, `strategies`, `context_tips`, and `recommended_products`.

### List products

```bash
curl http://127.0.0.1:8000/products
```

### Log a user interaction event

```bash
curl -X POST http://127.0.0.1:8000/event \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "product_id": 5, "event_type": "purchase"}'
```

### Retrieve events for a user

```bash
curl http://127.0.0.1:8000/events/1
```

---

## Frontend (Streamlit)

The Streamlit app (`frontend/app.py`) connects to the FastAPI backend at `http://127.0.0.1:8000` and provides three tabs:

| Tab | Description |
|---|---|
| 🔮 Churn Prediction | Enter customer details, predict churn, and view recommendations |
| 📦 Product Catalog | Browse products stored in the database |
| 📊 Log Event | Record a user interaction (view / click / purchase) |

The sidebar contains a **Train / Re-train Model** button that calls `POST /train`.

---

## Outputs

| Artefact | Location | Description |
|---|---|---|
| Trained model | `models/xgb_churn_model.joblib` | XGBoost classifier |
| Preprocessing artefacts | `models/artifacts.joblib` | Encoders, scaler, feature list |
| SQLite database | `db/smartshop.db` | Users, products, interactions |

---

## Reproducibility

- Training uses a fixed `random_state=42` for both the train/test split and the XGBoost model, so results are deterministic given the same dataset.
- The exact Python and library versions can be pinned with:

  ```bash
  pip freeze > requirements-lock.txt
  ```

### Environment variables

No environment variables are required for the default SQLite configuration.  
The database URL is hard-coded to `sqlite:///db/smartshop.db` in `db/database.py`.  
To point to a different database, update `DATABASE_URL` in that file or refactor it to read from an environment variable (e.g. `DATABASE_URL`).

---

## License

No license file is currently present in this repository.  
Until a license is explicitly added, the code is made available for viewing purposes only and no rights to use, modify, or distribute are granted.
