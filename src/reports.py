"""Report generation helpers for downloadable CSV executive summaries and full logs."""

from __future__ import annotations

from datetime import datetime
from typing import Any
import pandas as pd


def build_summary_report_df(
    kpis: dict[str, Any],
    pred_df: pd.DataFrame,
    source_name: str,
    data_origin: str,
    model_meta: dict[str, Any],
) -> pd.DataFrame:
    """Create a structured summary report DataFrame suitable for CSV export."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows: list[dict[str, Any]] = [
        {"Section": "Metadata", "Metric": "Report Generated At", "Value": generated_at},
        {"Section": "Metadata", "Metric": "Analyzed Dataset", "Value": source_name},
        {"Section": "Metadata", "Metric": "Prediction Origin", "Value": data_origin},
        {"Section": "Metadata", "Metric": "Model Type", "Value": model_meta.get("model_type", "RandomForestClassifier")},
        {"Section": "Metadata", "Metric": "Model Trained At", "Value": model_meta.get("trained_at", "N/A")},
        {"Section": "Traffic Summary", "Metric": "Total Network Records", "Value": kpis["total_records"]},
        {"Section": "Traffic Summary", "Metric": "Normal Traffic Count", "Value": kpis["normal_count"]},
        {"Section": "Traffic Summary", "Metric": "Detected Attacks", "Value": kpis["attack_count"]},
        {"Section": "Traffic Summary", "Metric": "Attack Detection Percentage (%)", "Value": kpis["attack_pct"]},
        {"Section": "Threat Levels", "Metric": "HIGH Threat Count", "Value": kpis["high_count"]},
        {"Section": "Threat Levels", "Metric": "MEDIUM Threat Count", "Value": kpis["medium_count"]},
        {"Section": "Threat Levels", "Metric": "LOW Threat Count", "Value": kpis["low_count"]},
    ]

    if pred_df is not None and not pred_df.empty:
        atk_counts = pred_df["predicted_attack_type"].value_counts()
        for atk_label, cnt in atk_counts.items():
            pct = round((int(cnt) / len(pred_df)) * 100.0, 2)
            rows.append(
                {
                    "Section": "Attack Breakdown",
                    "Metric": f"Class: {atk_label}",
                    "Value": f"{int(cnt)} ({pct}%)",
                }
            )

        avg_conf = round(float(pred_df["confidence"].mean()) * 100.0, 2)
        rows.append(
            {
                "Section": "Prediction Quality",
                "Metric": "Mean Prediction Confidence (%)",
                "Value": avg_conf,
            }
        )

    return pd.DataFrame(rows)


def build_detailed_predictions_csv(pred_df: pd.DataFrame) -> bytes:
    """Serialize full predicted records with threat levels and mitigations to UTF-8 CSV."""
    return pred_df.to_csv(index=False).encode("utf-8")
