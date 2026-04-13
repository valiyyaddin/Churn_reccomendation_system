import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train import train_pipeline

DATA_PATH = Path("data/customer_churn_dataset-testing-master.csv")


def main():
    print("=" * 60)
    print("  SmartShop AI — Train Churn Model")
    print("=" * 60)

    result = train_pipeline(DATA_PATH)
    metrics = result["metrics"]

    print(f"\nROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"F1 Score : {metrics['f1']:.4f}")
    print(f"Confusion Matrix: {metrics['confusion_matrix']}")

    print("\nFeature Importance:")
    print(result["feature_importance"].to_string(index=False))
    print("\nModel saved to models/")


if __name__ == "__main__":
    main()
