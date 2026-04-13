import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv
from db.database import init_db, SessionLocal
from db.models import User, Product
from src.preprocess import load_data

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def seed_products(db):
    if db.query(Product).first():
        print("Products table already seeded — skipping.")
        return
    path = DATA_DIR / "products.csv"
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            db.add(Product(
                id=int(row["ProductID"]),
                name=row["Name"],
                category=row["Category"],
                price=float(row["Price"]),
                description=row["Description"],
            ))
    db.commit()
    print(f"Seeded {db.query(Product).count()} products.")


def seed_users(db):
    if db.query(User).first():
        print("Users table already seeded — skipping.")
        return
    df = load_data(DATA_DIR / "customer_churn_dataset-testing-master.csv")
    sample = df.head(100)
    for _, r in sample.iterrows():
        db.add(User(
            id=int(r["CustomerID"]),
            age=int(r["Age"]),
            gender=r["Gender"],
            tenure=int(r["Tenure"]),
            usage_frequency=int(r["Usage Frequency"]),
            support_calls=int(r["Support Calls"]),
            payment_delay=int(r["Payment Delay"]),
            subscription_type=r["Subscription Type"],
            contract_length=r["Contract Length"],
            total_spend=float(r["Total Spend"]),
            last_interaction=int(r["Last Interaction"]),
        ))
    db.commit()
    print(f"Seeded {db.query(User).count()} users.")


def main():
    print("Initialising database...")
    init_db()
    db = SessionLocal()
    try:
        seed_products(db)
        seed_users(db)
    finally:
        db.close()
    print("Done.")


if __name__ == "__main__":
    main()
