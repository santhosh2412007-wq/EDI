"""Threat level classification, security alert generation, and KPI computation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import HIGH_SEVERITY_ATTACKS, MEDIUM_SEVERITY_ATTACKS

MITIGATION_PLAYBOOK = {
    "DoS": "Rate-limit source host, enable SYN cookies, and block abusive IP at perimeter firewall.",
    "DDoS": "Activate upstream DDoS scrubbing, apply geo/rate ACLs, and isolate targeted service VIP.",
    "Port Scanning": "Block scanning IP temporarily, audit exposed ports, and verify IDS/IPS signature rules.",
    "Brute Force": "Enforce account lockout/MFA, block offending IP on SSH/FTP/HTTP auth endpoints, and review auth logs.",
    "Probe": "Restrict ICMP/recon probes at edge router and verify host firewall segmentation.",
    "Normal": "No action required; continue standard baseline monitoring.",
}


def classify_threat_levels(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Classify predicted records into HIGH, MEDIUM, or LOW threat levels with rationale."""
    df = pred_df.copy()

    attack_types = df["predicted_attack_type"].astype(str)
    confidences = df["confidence"].astype(float)
    num_compromised = (
        pd.to_numeric(df["num_compromised"], errors="coerce").fillna(0)
        if "num_compromised" in df.columns
        else pd.Series(0, index=df.index)
    )
    failed_logins = (
        pd.to_numeric(df["failed_logins"], errors="coerce").fillna(0)
        if "failed_logins" in df.columns
        else pd.Series(0, index=df.index)
    )

    levels: list[str] = []
    reasons: list[str] = []

    for atk, conf, comp, fails in zip(attack_types, confidences, num_compromised, failed_logins):
        atk_norm = atk.strip()
        if atk_norm.lower() == "normal":
            if conf < 0.60:
                levels.append("MEDIUM")
                reasons.append(f"Borderline Normal traffic (low model confidence {conf:.1%}); review recommended.")
            else:
                levels.append("LOW")
                reasons.append(f"Normal baseline network activity ({conf:.1%} confidence).")
        elif atk_norm in HIGH_SEVERITY_ATTACKS:
            if conf >= 0.65 or comp > 0:
                levels.append("HIGH")
                reasons.append(f"High-severity {atk_norm} signature detected ({conf:.1%} confidence).")
            else:
                levels.append("MEDIUM")
                reasons.append(f"Suspected {atk_norm} activity with moderate confidence ({conf:.1%}).")
        elif atk_norm in MEDIUM_SEVERITY_ATTACKS:
            if comp > 0 or fails >= 5:
                levels.append("HIGH")
                reasons.append(f"Escalated {atk_norm} with compromise/login indicators ({conf:.1%} confidence).")
            else:
                levels.append("MEDIUM")
                reasons.append(f"Suspicious reconnaissance / {atk_norm} activity ({conf:.1%} confidence).")
        else:
            # Supports any attack labels learned from custom user-trained datasets
            if conf >= 0.75:
                levels.append("HIGH")
                reasons.append(f"High-confidence {atk_norm} attack detected ({conf:.1%}).")
            else:
                levels.append("MEDIUM")
                reasons.append(f"Suspicious {atk_norm} activity detected ({conf:.1%}).")

    df["threat_level"] = levels
    df["threat_reason"] = reasons
    df["recommended_action"] = [
        MITIGATION_PLAYBOOK.get(atk, "Investigate anomalous flow, correlate endpoint logs, and isolate host if confirmed.")
        for atk in attack_types
    ]
    return df


def compute_dashboard_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute summary metrics for the Home Dashboard and Reports."""
    if df is None or df.empty:
        return {
            "total_records": 0,
            "normal_count": 0,
            "attack_count": 0,
            "high_count": 0,
            "medium_count": 0,
            "low_count": 0,
            "attack_pct": 0.0,
        }

    total = int(len(df))
    normal = int((df["traffic_category"] == "Normal").sum())
    attacks = int((df["traffic_category"] == "Attack").sum())
    high = int((df["threat_level"] == "HIGH").sum())
    medium = int((df["threat_level"] == "MEDIUM").sum())
    low = int((df["threat_level"] == "LOW").sum())
    attack_pct = round((attacks / total) * 100.0, 2) if total > 0 else 0.0

    return {
        "total_records": total,
        "normal_count": normal,
        "attack_count": attacks,
        "high_count": high,
        "medium_count": medium,
        "low_count": low,
        "attack_pct": attack_pct,
    }


def generate_security_alerts(df: pd.DataFrame, include_low: bool = False) -> pd.DataFrame:
    """Extract and prioritize security alerts from classified traffic predictions."""
    if df is None or df.empty:
        return pd.DataFrame()

    if include_low:
        alerts = df.copy()
    else:
        alerts = df[df["threat_level"].isin(["HIGH", "MEDIUM"])].copy()

    if alerts.empty:
        return alerts

    priority_map = {"HIGH": 1, "MEDIUM": 2, "LOW": 3}
    alerts["_priority_rank"] = alerts["threat_level"].map(priority_map).fillna(9)
    alerts = alerts.sort_values(
        by=["_priority_rank", "confidence", "timestamp"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    alerts["alert_id"] = [f"ALT-{idx + 1:04d}" for idx in range(len(alerts))]

    preferred_cols = [
        "alert_id",
        "threat_level",
        "predicted_attack_type",
        "confidence",
        "timestamp",
        "src_ip",
        "dst_ip",
        "dst_port",
        "protocol_type",
        "service",
        "threat_reason",
        "recommended_action",
    ]
    existing_cols = [c for c in preferred_cols if c in alerts.columns]
    return alerts[existing_cols]
