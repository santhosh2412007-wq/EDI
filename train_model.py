"""CLI script to generate datasets and train/evaluate the Random Forest model."""

from __future__ import annotations

import pandas as pd

from src.config import TRAIN_DATASET_PATH
from src.dataset_generator import ensure_datasets_exist
from src.ml_model import train_and_evaluate


def main() -> None:
    print("Ensuring training and sample datasets exist...")
    ensure_datasets_exist()

    df = pd.read_csv(TRAIN_DATASET_PATH)
    print(f"Loaded training dataset: {TRAIN_DATASET_PATH} ({len(df):,} rows)")

    _, metadata = train_and_evaluate(df, save_artifacts=True)
    m = metadata["metrics"]
    print("\n=== Random Forest Evaluation (Held-Out Test Set) ===")
    print(f"Train / Test Split : {metadata['train_samples']:,} / {metadata['test_samples']:,}")
    print(f"Accuracy           : {m['accuracy']:.4f}")
    print(f"Precision (wt)     : {m['precision_weighted']:.4f}")
    print(f"Recall (wt)        : {m['recall_weighted']:.4f}")
    print(f"F1-Score (wt)      : {m['f1_weighted']:.4f}")
    print(f"Classes            : {', '.join(metadata['classes'])}")
    print("\nModel and metadata saved successfully.")


if __name__ == "__main__":
    main()
