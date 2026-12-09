"""CSV validation, missing value handling, and preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    OPTIONAL_CONTEXT_COLUMNS,
    REQUIRED_FEATURE_COLUMNS,
)


@dataclass
class ValidationResult:
    """Structured outcome of CSV schema validation and cleaning."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_columns: list[str] = field(default_factory=list)
    rows_before: int = 0
    rows_after: int = 0
    dropped_rows: int = 0
    missing_values_before: dict[str, int] = field(default_factory=dict)
    imputed_counts: dict[str, int] = field(default_factory=dict)
    cleaned_df: pd.DataFrame | None = None


def validate_and_clean_dataframe(raw_df: pd.DataFrame) -> ValidationResult:
    """Validate required network columns, handle missing values, and normalize types.

    Does not touch any target labels unless present (preserved separately if needed).
    """
    if raw_df is None or raw_df.empty:
        return ValidationResult(
            is_valid=False,
            errors=["The uploaded CSV file is empty or contains no data rows."],
        )

    df = raw_df.copy()
    df.columns = [str(col).strip().lower() for col in df.columns]

    missing_cols = [col for col in REQUIRED_FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        return ValidationResult(
            is_valid=False,
            errors=[
                "Uploaded CSV is missing required network traffic feature columns: "
                + ", ".join(missing_cols)
            ],
            missing_columns=missing_cols,
            rows_before=len(df),
        )

    rows_before = len(df)
    warnings: list[str] = []

    # Replace common string placeholders for missing values
    df = df.replace(["", " ", "NA", "N/A", "null", "NULL", "None", "?", "-"], np.nan)

    # Coerce numeric feature columns
    for col in NUMERIC_FEATURES:
        non_null_before = df[col].notna().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        coerced_nans = non_null_before - df[col].notna().sum()
        if coerced_nans > 0:
            warnings.append(
                f"Column '{col}' contained {coerced_nans} non-numeric value(s) that were converted to NaN and imputed."
            )

    # Record missing values across required columns before cleaning
    missing_before = {
        col: int(df[col].isna().sum())
        for col in REQUIRED_FEATURE_COLUMNS
        if df[col].isna().sum() > 0
    }

    # Drop rows where more than half of required features are missing
    threshold = max(1, len(REQUIRED_FEATURE_COLUMNS) // 2)
    valid_feature_counts = df[REQUIRED_FEATURE_COLUMNS].notna().sum(axis=1)
    corrupt_mask = valid_feature_counts < threshold
    dropped_rows = int(corrupt_mask.sum())
    if dropped_rows > 0:
        df = df.loc[~corrupt_mask].copy()
        warnings.append(
            f"Dropped {dropped_rows} severely incomplete row(s) missing more than 50% of required features."
        )

    if df.empty:
        return ValidationResult(
            is_valid=False,
            errors=["No valid rows remained after removing severely incomplete records."],
            rows_before=rows_before,
            dropped_rows=dropped_rows,
            missing_values_before=missing_before,
        )

    imputed_counts: dict[str, int] = {}

    # Impute numeric features with median (fallback to 0.0) and enforce valid non-negative bounds
    for col in NUMERIC_FEATURES:
        na_count = int(df[col].isna().sum())
        if na_count > 0:
            median_val = df[col].median()
            fill_val = float(median_val) if pd.notna(median_val) else 0.0
            df[col] = df[col].fillna(fill_val)
            imputed_counts[col] = na_count

        # Replace infinities and clamp negative values for physical counts/rates
        df[col] = df[col].replace([np.inf, -np.inf], 0.0).clip(lower=0.0)
        if col.endswith("_rate"):
            df[col] = df[col].clip(upper=1.0)

    # Clean and impute categorical features
    for col in CATEGORICAL_FEATURES:
        na_count = int(df[col].isna().sum())
        if na_count > 0:
            mode_series = df[col].dropna().mode()
            fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "unknown"
            df[col] = df[col].fillna(fill_val)
            imputed_counts[col] = na_count
        df[col] = df[col].astype(str).str.strip().str.lower()

    # Preserve/fill optional context columns safely
    if "timestamp" in df.columns:
        df["timestamp"] = df["timestamp"].fillna("N/A").astype(str)
    else:
        df["timestamp"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")

    for opt_col in OPTIONAL_CONTEXT_COLUMNS:
        if opt_col not in df.columns:
            df[opt_col] = "N/A" if opt_col != "dst_port" else 0
        elif opt_col != "timestamp":
            df[opt_col] = df[opt_col].fillna("N/A" if opt_col != "dst_port" else 0)

    df = df.reset_index(drop=True)

    return ValidationResult(
        is_valid=True,
        warnings=warnings,
        rows_before=rows_before,
        rows_after=len(df),
        dropped_rows=dropped_rows,
        missing_values_before=missing_before,
        imputed_counts=imputed_counts,
        cleaned_df=df,
    )
