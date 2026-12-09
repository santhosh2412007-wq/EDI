"""Random Forest training, leakage-free evaluation, persistence, and inference."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    METADATA_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    REQUIRED_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TRAIN_DATASET_PATH,
)
from src.dataset_generator import ensure_datasets_exist


def build_rf_pipeline(
    n_estimators: int = 150,
    max_depth: int = 18,
    random_state: int = 42,
) -> Pipeline:
    """Create a scikit-learn Pipeline so preprocessing fits strictly on training splits."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def _aggregate_feature_importances(pipeline: Pipeline) -> list[dict[str, float | str]]:
    """Aggregate one-hot encoded Random Forest importances back to original input features."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier: RandomForestClassifier = pipeline.named_steps["classifier"]

    raw_names = list(preprocessor.get_feature_names_out())
    raw_importances = classifier.feature_importances_

    grouped: dict[str, float] = {col: 0.0 for col in REQUIRED_FEATURE_COLUMNS}
    for name, imp in zip(raw_names, raw_importances):
        if name.startswith("num__"):
            base_name = name[len("num__"):]
            grouped[base_name] = grouped.get(base_name, 0.0) + float(imp)
        elif name.startswith("cat__"):
            encoded_name = name[len("cat__"):]
            matched = next(
                (c for c in CATEGORICAL_FEATURES if encoded_name.startswith(f"{c}_")),
                encoded_name,
            )
            grouped[matched] = grouped.get(matched, 0.0) + float(imp)

    sorted_items = sorted(grouped.items(), key=lambda x: x[1], reverse=True)
    return [{"feature": k, "importance": round(v, 5)} for k, v in sorted_items]


def train_and_evaluate(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 150,
    max_depth: int = 18,
    dataset_source: str = "Synthetic NSL-KDD-Inspired Benchmark Dataset",
    save_artifacts: bool = True,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train Random Forest using strict train/test split before preprocessing to avoid leakage."""
    data = df.copy()
    data.columns = [str(c).strip().lower() for c in data.columns]

    missing_reqs = [c for c in REQUIRED_FEATURE_COLUMNS + [TARGET_COLUMN] if c not in data.columns]
    if missing_reqs:
        raise ValueError(f"Training dataset missing required columns: {missing_reqs}")

    # Drop rows without target labels
    data = data.dropna(subset=[TARGET_COLUMN]).copy()
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(str).str.strip()

    for col in NUMERIC_FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for col in CATEGORICAL_FEATURES:
        data[col] = data[col].astype(str).str.strip().str.lower()

    X = data[REQUIRED_FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    if y.nunique() < 2:
        raise ValueError("Training dataset must contain at least 2 distinct target classes.")

    # Split BEFORE fitting any imputer, scaler, or encoder (prevents data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    pipeline = build_rf_pipeline(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    train_acc = float(accuracy_score(y_train, pipeline.predict(X_train)))

    labels = list(pipeline.classes_)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)

    metadata: dict[str, Any] = {
        "model_type": "RandomForestClassifier",
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_source": dataset_source,
        "total_samples": int(len(data)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_size": float(test_size),
        "classes": labels,
        "n_estimators": int(n_estimators),
        "max_depth": int(max_depth),
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision_weighted": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "recall_weighted": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "train_accuracy": round(train_acc, 4),
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "feature_importances": _aggregate_feature_importances(pipeline),
    }

    if save_artifacts:
        save_model(pipeline, metadata)

    return pipeline, metadata


def save_model(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> None:
    """Persist trained sklearn Pipeline and evaluation metadata to disk."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_model(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[Pipeline, dict[str, Any]]:
    """Load trained Pipeline and metadata from disk."""
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Trained model artifacts not found. Run train_model.py first.")
    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return pipeline, metadata


def ensure_model_ready() -> tuple[Pipeline, dict[str, Any]]:
    """Load saved model, or generate dataset and train if artifacts do not exist yet."""
    ensure_datasets_exist()
    if MODEL_PATH.exists() and METADATA_PATH.exists():
        return load_model()
    df = pd.read_csv(TRAIN_DATASET_PATH)
    return train_and_evaluate(df, save_artifacts=True)


def predict_traffic(cleaned_df: pd.DataFrame, pipeline: Pipeline) -> pd.DataFrame:
    """Run Random Forest inference strictly using classes learned by `pipeline`.

    Returns a copy of `cleaned_df` enriched with:
    - predicted_attack_type (strictly in pipeline.classes_)
    - traffic_category ("Normal" or "Attack")
    - confidence (0.0 - 1.0)
    - secondary_prediction & secondary_confidence
    """
    result = cleaned_df.copy()
    X = result[REQUIRED_FEATURE_COLUMNS]

    preds = pipeline.predict(X)
    probas = pipeline.predict_proba(X)
    classes = np.array(pipeline.classes_)

    top_idx = np.argmax(probas, axis=1)
    top_conf = probas[np.arange(len(result)), top_idx]

    # Compute runner-up class & probability for analyst inspection
    if len(classes) > 1:
        sorted_indices = np.argsort(probas, axis=1)[:, ::-1]
        second_idx = sorted_indices[:, 1]
        second_labels = classes[second_idx]
        second_conf = probas[np.arange(len(result)), second_idx]
    else:
        second_labels = np.array(["N/A"] * len(result))
        second_conf = np.zeros(len(result))

    result["predicted_attack_type"] = preds.astype(str)
    result["traffic_category"] = np.where(
        result["predicted_attack_type"].str.lower() == "normal",
        "Normal",
        "Attack",
    )
    result["confidence"] = np.round(top_conf, 4)
    result["secondary_prediction"] = second_labels.astype(str)
    result["secondary_confidence"] = np.round(second_conf, 4)
    return result
