"""Interactive Plotly charts styled for the dark-navy cybersecurity theme."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import COLORS, THREAT_COLORS

ATTACK_PALETTE = [
    "#06b6d4",
    "#ef4444",
    "#f59e0b",
    "#3b82f6",
    "#a855f7",
    "#ec4899",
    "#10b981",
]


def _apply_cyber_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color=COLORS["text_primary"], size=16)),
        paper_bgcolor="rgba(15, 28, 51, 0.85)",
        plot_bgcolor="rgba(7, 13, 25, 0.65)",
        font=dict(color=COLORS["text_primary"], family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=40, r=24, t=52, b=40),
        legend=dict(
            bgcolor="rgba(15, 28, 51, 0.6)",
            bordercolor=COLORS["border"],
            borderwidth=1,
            font=dict(color=COLORS["text_primary"]),
        ),
        xaxis=dict(gridcolor="rgba(30, 58, 95, 0.55)", zerolinecolor=COLORS["border"]),
        yaxis=dict(gridcolor="rgba(30, 58, 95, 0.55)", zerolinecolor=COLORS["border"]),
    )
    return fig


def plot_normal_vs_attack(pred_df: pd.DataFrame) -> go.Figure:
    """Donut chart comparing Normal vs Attack traffic."""
    counts = pred_df["traffic_category"].value_counts().reindex(["Normal", "Attack"], fill_value=0)
    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts.index.tolist(),
                values=counts.values.tolist(),
                hole=0.58,
                marker=dict(
                    colors=[COLORS["low"], COLORS["high"]],
                    line=dict(color=COLORS["bg_primary"], width=2),
                ),
                textinfo="label+percent+value",
                textfont=dict(color=COLORS["text_primary"]),
            )
        ]
    )
    return _apply_cyber_layout(fig, "Normal vs Attack Traffic")


def plot_attack_type_distribution(pred_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of predicted traffic / attack classes."""
    counts = pred_df["predicted_attack_type"].value_counts().reset_index()
    counts.columns = ["Attack Type", "Count"]
    counts = counts.sort_values("Count", ascending=True)

    color_map = {"Normal": COLORS["low"]}
    colors = [
        color_map.get(lbl, ATTACK_PALETTE[i % len(ATTACK_PALETTE)])
        for i, lbl in enumerate(counts["Attack Type"])
    ]

    fig = go.Figure(
        go.Bar(
            x=counts["Count"],
            y=counts["Attack Type"],
            orientation="h",
            marker=dict(color=colors, line=dict(color=COLORS["border"], width=1)),
            text=counts["Count"],
            textposition="auto",
        )
    )
    fig.update_xaxes(title_text="Record Count")
    fig.update_yaxes(title_text="")
    return _apply_cyber_layout(fig, "Attack Type Distribution")


def plot_threat_level_distribution(pred_df: pd.DataFrame) -> go.Figure:
    """Bar chart of LOW, MEDIUM, and HIGH threat counts."""
    order = ["HIGH", "MEDIUM", "LOW"]
    counts = pred_df["threat_level"].value_counts().reindex(order, fill_value=0)
    fig = go.Figure(
        go.Bar(
            x=counts.index.tolist(),
            y=counts.values.tolist(),
            marker=dict(
                color=[THREAT_COLORS[lvl] for lvl in order],
                line=dict(color=COLORS["bg_primary"], width=1.5),
            ),
            text=counts.values.tolist(),
            textposition="auto",
        )
    )
    fig.update_xaxes(title_text="Threat Level")
    fig.update_yaxes(title_text="Record Count")
    return _apply_cyber_layout(fig, "Threat Level Distribution")


def plot_attack_trends(pred_df: pd.DataFrame) -> go.Figure:
    """Line/area trend chart over parsed timestamps or sequential record windows."""
    df = pred_df.copy()
    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")

    if parsed_ts.notna().sum() >= max(2, int(len(df) * 0.5)):
        df["_ts"] = parsed_ts
        df = df.dropna(subset=["_ts"]).sort_values("_ts")
        span_hours = (df["_ts"].max() - df["_ts"].min()).total_seconds() / 3600.0
        freq = "15min" if span_hours <= 12 else ("1h" if span_hours <= 72 else "1D")
        df["bucket"] = df["_ts"].dt.floor(freq)
        grouped = (
            df.groupby(["bucket", "traffic_category"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        x_col = "bucket"
        x_title = f"Timestamp ({freq} buckets)"
    else:
        bucket_size = max(1, len(df) // 20)
        df["bucket"] = (np.arange(len(df)) // bucket_size) + 1
        grouped = (
            df.groupby(["bucket", "traffic_category"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        x_col = "bucket"
        x_title = "Record Window Sequence"

    fig = go.Figure()
    if "Normal" in grouped.columns:
        fig.add_trace(
            go.Scatter(
                x=grouped[x_col],
                y=grouped["Normal"],
                mode="lines+markers",
                name="Normal",
                line=dict(color=COLORS["low"], width=2.5),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.12)",
            )
        )
    if "Attack" in grouped.columns:
        fig.add_trace(
            go.Scatter(
                x=grouped[x_col],
                y=grouped["Attack"],
                mode="lines+markers",
                name="Attack",
                line=dict(color=COLORS["high"], width=2.8),
                fill="tozeroy",
                fillcolor="rgba(239, 68, 68, 0.16)",
            )
        )

    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text="Flows Detected")
    return _apply_cyber_layout(fig, "Attack Trends Over Time / Traffic Window")


def plot_network_traffic_analysis(pred_df: pd.DataFrame) -> go.Figure:
    """Scatter plot of connection rate (`count`) vs `src_bytes` colored by attack class."""
    plot_df = pred_df.copy()
    if len(plot_df) > 2500:
        plot_df = plot_df.sample(2500, random_state=42)

    plot_df["src_bytes_plot"] = np.log10(plot_df["src_bytes"].astype(float) + 1.0)

    color_map = {
        "Normal": COLORS["low"],
        "DoS": "#ef4444",
        "DDoS": "#f97316",
        "Port Scanning": "#f59e0b",
        "Brute Force": "#a855f7",
        "Probe": "#06b6d4",
    }

    fig = px.scatter(
        plot_df,
        x="count",
        y="src_bytes_plot",
        color="predicted_attack_type",
        color_discrete_map=color_map,
        hover_data=["protocol_type", "service", "flag", "threat_level", "confidence"],
        labels={
            "count": "Host Connection Rate (count)",
            "src_bytes_plot": "log10(Source Bytes + 1)",
            "predicted_attack_type": "Predicted Class",
        },
        opacity=0.82,
    )
    return _apply_cyber_layout(fig, "Network Traffic Analysis: Connection Rate vs Source Bytes")


def plot_protocol_service_breakdown(pred_df: pd.DataFrame) -> go.Figure:
    """Stacked bar chart showing threat levels across protocols and services."""
    grouped = (
        pred_df.groupby(["protocol_type", "threat_level"])
        .size()
        .reset_index(name="count")
    )
    fig = px.bar(
        grouped,
        x="protocol_type",
        y="count",
        color="threat_level",
        color_discrete_map=THREAT_COLORS,
        barmode="stack",
        labels={"protocol_type": "Protocol", "count": "Records", "threat_level": "Threat Level"},
    )
    return _apply_cyber_layout(fig, "Protocol Breakdown by Threat Level")


def plot_confusion_matrix(cm: list[list[int]], labels: list[str]) -> go.Figure:
    """Annotated heatmap of the Random Forest test-set confusion matrix."""
    z = np.array(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale=[[0.0, "#0b1426"], [0.5, "#1d4ed8"], [1.0, "#06b6d4"]],
            text=z,
            texttemplate="%{text}",
            textfont={"color": "#ffffff", "size": 12},
            hoverongaps=False,
        )
    )
    fig.update_xaxes(title_text="Predicted Label")
    fig.update_yaxes(title_text="Actual Label", autorange="reversed")
    return _apply_cyber_layout(fig, "Test Set Confusion Matrix (Leakage-Free Split)", height=430)


def plot_feature_importance(feature_importances: list[dict], top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of top Random Forest feature importances."""
    top_df = pd.DataFrame(feature_importances[:top_n]).sort_values("importance", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=top_df["importance"],
            y=top_df["feature"],
            orientation="h",
            marker=dict(color=COLORS["cyan"], line=dict(color=COLORS["blue"], width=1)),
            text=[f"{v:.3f}" for v in top_df["importance"]],
            textposition="auto",
        )
    )
    fig.update_xaxes(title_text="Relative Importance")
    fig.update_yaxes(title_text="")
    return _apply_cyber_layout(fig, f"Top {len(top_df)} Feature Importances (Random Forest)", height=430)
