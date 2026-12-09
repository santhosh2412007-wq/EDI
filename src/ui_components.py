"""Streamlit UI styling, reusable cyber cards, and module renderers."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.charts import (
    plot_attack_trends,
    plot_attack_type_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_network_traffic_analysis,
    plot_normal_vs_attack,
    plot_protocol_service_breakdown,
    plot_threat_level_distribution,
)
from src.config import (
    COLORS,
    FEATURE_DESCRIPTIONS,
    REQUIRED_FEATURE_COLUMNS,
    SAMPLE_MIXED_PATH,
    SAMPLE_TRAFFIC_PATH,
    TARGET_COLUMN,
    THREAT_COLORS,
)
from src.ml_model import predict_traffic, train_and_evaluate
from src.preprocessing import validate_and_clean_dataframe
from src.reports import build_detailed_predictions_csv, build_summary_report_df
from src.storage import (
    clear_prediction_history,
    get_prediction_history,
    get_prediction_runs,
    save_prediction_run,
)
from src.threat_engine import (
    classify_threat_levels,
    compute_dashboard_kpis,
    generate_security_alerts,
)


def inject_cyber_css() -> None:
    """Apply dark-navy cybersecurity theme CSS and custom component styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: radial-gradient(circle at top right, #0d1d3a 0%, {COLORS['bg_primary']} 58%);
            color: {COLORS['text_primary']};
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #091224 0%, #0d1930 100%);
            border-right: 1px solid {COLORS['border']};
        }}
        .cyber-header {{
            background: linear-gradient(135deg, rgba(15, 28, 51, 0.96), rgba(19, 35, 66, 0.9));
            border: 1px solid {COLORS['border']};
            border-left: 4px solid {COLORS['cyan']};
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        }}
        .cyber-header h1 {{
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: {COLORS['text_primary']};
            letter-spacing: 0.2px;
        }}
        .cyber-header p {{
            margin: 0.3rem 0 0 0;
            color: {COLORS['text_secondary']};
            font-size: 0.92rem;
        }}
        .kpi-card {{
            background: linear-gradient(160deg, {COLORS['bg_card']} 0%, {COLORS['bg_card_alt']} 100%);
            border: 1px solid {COLORS['border']};
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
            margin-bottom: 0.65rem;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {COLORS['text_secondary']};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.7rem;
            font-weight: 700;
            line-height: 1.15;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {COLORS['text_secondary']};
            margin-top: 0.25rem;
        }}
        .badge {{
            display: inline-block;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }}
        .badge-high {{
            background: rgba(239, 68, 68, 0.18);
            color: #fca5a5;
            border: 1px solid {COLORS['high']};
        }}
        .badge-medium {{
            background: rgba(245, 158, 11, 0.18);
            color: #fcd34d;
            border: 1px solid {COLORS['medium']};
        }}
        .badge-low {{
            background: rgba(16, 185, 129, 0.18);
            color: #6ee7b7;
            border: 1px solid {COLORS['low']};
        }}
        .badge-info {{
            background: rgba(6, 182, 212, 0.15);
            color: #67e8f9;
            border: 1px solid {COLORS['cyan']};
        }}
        .alert-card {{
            background: rgba(15, 28, 51, 0.92);
            border: 1px solid {COLORS['border']};
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }}
        .alert-card-high {{
            border-left: 5px solid {COLORS['high']};
            background: linear-gradient(90deg, rgba(239, 68, 68, 0.12), rgba(15, 28, 51, 0.95));
        }}
        .alert-card-medium {{
            border-left: 5px solid {COLORS['medium']};
            background: linear-gradient(90deg, rgba(245, 158, 11, 0.10), rgba(15, 28, 51, 0.95));
        }}
        .alert-card-low {{
            border-left: 5px solid {COLORS['low']};
        }}
        div.stButton > button {{
            border-radius: 8px;
            border: 1px solid {COLORS['cyan']};
            background: linear-gradient(135deg, #0e7490, #1d4ed8);
            color: #ffffff;
            font-weight: 600;
        }}
        div.stButton > button:hover {{
            border-color: {COLORS['cyan_bright']};
            background: linear-gradient(135deg, #06b6d4, #2563eb);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str | int | float, accent: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color: {accent};">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_origin_banner(source_name: str | None, data_origin: str | None) -> None:
    if not source_name:
        return
    is_sample = "sample" in (data_origin or "").lower()
    badge_text = "Sample Test CSV (Evaluated by Trained RF Model)" if is_sample else "User Uploaded CSV (Trained RF Model)"
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:0.9rem;">
            <span class="badge badge-info">{badge_text}</span>
            <span style="color:{COLORS['text_secondary']};font-size:0.88rem;">
                Active Source: <strong style="color:{COLORS['text_primary']};">{source_name}</strong>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_full_analysis_pipeline(
    raw_df: pd.DataFrame,
    source_name: str,
    data_origin: str,
    pipeline: Any,
    persist_to_db: bool = True,
) -> tuple[bool, Any]:
    """Validate, clean, predict, classify threats, generate alerts, and optionally save to SQLite."""
    validation = validate_and_clean_dataframe(raw_df)
    if not validation.is_valid or validation.cleaned_df is None:
        return False, validation

    pred_df = predict_traffic(validation.cleaned_df, pipeline)
    classified_df = classify_threat_levels(pred_df)
    kpis = compute_dashboard_kpis(classified_df)
    alerts_df = generate_security_alerts(classified_df, include_low=False)

    run_id = None
    if persist_to_db:
        run_id = save_prediction_run(
            classified_df,
            kpis=kpis,
            source_name=source_name,
            data_origin=data_origin,
        )

    st.session_state["raw_df"] = raw_df
    st.session_state["validation_result"] = validation
    st.session_state["pred_df"] = classified_df
    st.session_state["kpis"] = kpis
    st.session_state["alerts_df"] = alerts_df
    st.session_state["source_name"] = source_name
    st.session_state["data_origin"] = data_origin
    st.session_state["last_run_id"] = run_id
    return True, validation


def _style_threat_column(val: str) -> str:
    color = THREAT_COLORS.get(str(val), COLORS["text_primary"])
    return f"color: {color}; font-weight: 700;"


def _require_analyzed_data() -> bool:
    if st.session_state.get("pred_df") is None:
        st.info(
            "No network traffic dataset has been analyzed yet. Upload a CSV or load a sample dataset in **Upload Network Data**, or run a quick analysis below."
        )
        return False
    return True


def render_home_dashboard(pipeline: Any, model_meta: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="cyber-header">
            <h1>🛡️ AI-Based Cyber Attack Prediction Dashboard</h1>
            <p>Real-time network flow inspection, Random Forest attack classification, threat scoring, and SOC alerting.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("pred_df") is None:
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown(
                """
                ### Getting Started
                1. Go to **Upload Network Data** to upload your own network/log CSV file, **or**
                2. Click **Analyze Sample Network Traffic** to inspect 250 realistic test flows using the genuinely trained Random Forest model.
                3. Review **Threat Levels**, **Security Alerts**, **Attack Analytics**, **Prediction History**, and download **Reports**.
                """
            )
            if st.button("🚀 Analyze Included Sample Network Traffic (Trained RF Model)"):
                with st.spinner("Validating, cleaning, and running Random Forest predictions..."):
                    sample_df = pd.read_csv(SAMPLE_TRAFFIC_PATH)
                    run_full_analysis_pipeline(
                        sample_df,
                        source_name="sample_network_traffic.csv",
                        data_origin="Included Sample CSV (Evaluated by Trained RF Model)",
                        pipeline=pipeline,
                        persist_to_db=True,
                    )
                st.rerun()
        with c2:
            m = model_meta.get("metrics", {})
            render_kpi_card("Model Status", "READY", COLORS["low"], model_meta.get("model_type", "RandomForestClassifier"))
            render_kpi_card("Test Accuracy", f"{m.get('accuracy', 0.0):.2%}", COLORS["cyan"], f"Held-out n={model_meta.get('test_samples', 0):,}")
        return

    render_origin_banner(st.session_state.get("source_name"), st.session_state.get("data_origin"))
    kpis = st.session_state["kpis"]
    pred_df: pd.DataFrame = st.session_state["pred_df"]

    r1 = st.columns(4)
    with r1[0]:
        render_kpi_card("Total Network Records", f"{kpis['total_records']:,}", COLORS["blue"], "Cleaned & evaluated flows")
    with r1[1]:
        render_kpi_card("Normal Traffic Count", f"{kpis['normal_count']:,}", COLORS["low"], "Benign baseline traffic")
    with r1[2]:
        render_kpi_card("Detected Attacks", f"{kpis['attack_count']:,}", COLORS["high"], "Malicious / anomalous flows")
    with r1[3]:
        render_kpi_card("Attack Detection %", f"{kpis['attack_pct']:.2f}%", COLORS["cyan_bright"], "Share of flows flagged")

    r2 = st.columns(3)
    with r2[0]:
        render_kpi_card("High Threat Count", f"{kpis['high_count']:,}", COLORS["high"], "Immediate SOC response")
    with r2[1]:
        render_kpi_card("Medium Threat Count", f"{kpis['medium_count']:,}", COLORS["medium"], "Suspicious / recon activity")
    with r2[2]:
        render_kpi_card("Low Threat Count", f"{kpis['low_count']:,}", COLORS["low"], "Normal / low-risk activity")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_normal_vs_attack(pred_df), use_container_width=True)
    with c2:
        st.plotly_chart(plot_threat_level_distribution(pred_df), use_container_width=True)

    st.subheader("Top Priority Security Alerts")
    alerts_df = st.session_state.get("alerts_df", pd.DataFrame())
    if alerts_df.empty:
        st.success("No MEDIUM or HIGH threat alerts detected in the active traffic dataset.")
    else:
        st.dataframe(alerts_df.head(8), use_container_width=True, hide_index=True)


def render_upload_module(pipeline: Any) -> None:
    st.markdown(
        """
        <div class="cyber-header">
            <h1>📂 Upload Network Data</h1>
            <p>Upload CSV network traffic logs, validate required schema columns, inspect missing value cleaning, and run AI predictions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_up, col_sample = st.columns([1.6, 1.0])
    with col_up:
        uploaded = st.file_uploader(
            "Upload Network Traffic / Log CSV File",
            type=["csv"],
            help="CSV must contain the 19 required network flow feature columns.",
        )
    with col_sample:
        st.markdown("**Quick Test Datasets (Evaluated by Trained Model)**")
        b1, b2 = st.columns(2)
        load_sample_1 = b1.button("Load Standard Sample (250 rows)")
        load_sample_2 = b2.button("Load Incident Sample (420 rows)")

        sample_bytes = SAMPLE_TRAFFIC_PATH.read_bytes() if SAMPLE_TRAFFIC_PATH.exists() else b""
        if sample_bytes:
            st.download_button(
                "⬇️ Download Sample CSV Template",
                data=sample_bytes,
                file_name="sample_network_traffic.csv",
                mime="text/csv",
            )

    with st.expander("📋 Required CSV Columns & Schema Reference"):
        schema_df = pd.DataFrame(
            [{"Column": col, "Description": desc} for col, desc in FEATURE_DESCRIPTIONS.items()]
        )
        st.dataframe(schema_df, use_container_width=True, hide_index=True)
        st.caption("Optional context columns supported: `timestamp`, `src_ip`, `dst_ip`, `dst_port`.")

    raw_df = None
    source_name = None
    data_origin = None

    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            source_name = uploaded.name
            data_origin = "User Uploaded CSV (Evaluated by Trained RF Model)"
        except Exception as exc:
            st.error(f"Failed to read uploaded CSV file: {exc}")
            return
    elif load_sample_1:
        raw_df = pd.read_csv(SAMPLE_TRAFFIC_PATH)
        source_name = "sample_network_traffic.csv"
        data_origin = "Included Sample CSV (Evaluated by Trained RF Model)"
    elif load_sample_2:
        raw_df = pd.read_csv(SAMPLE_MIXED_PATH)
        source_name = "sample_mixed_attack_logs.csv"
        data_origin = "Included Sample CSV (Evaluated by Trained RF Model)"

    if raw_df is not None and source_name is not None:
        with st.spinner(f"Validating, cleaning, and predicting on {source_name}..."):
            ok, validation = run_full_analysis_pipeline(
                raw_df,
                source_name=source_name,
                data_origin=data_origin or "CSV",
                pipeline=pipeline,
                persist_to_db=True,
            )
        if not ok:
            for err in validation.errors:
                st.error(err)
            if validation.missing_columns:
                st.warning("Missing columns: " + ", ".join(validation.missing_columns))
            return
        st.success(
            f"Successfully validated, cleaned, and analyzed **{source_name}** "
            f"({validation.rows_after:,} records processed; saved as Run #{st.session_state.get('last_run_id')})."
        )

    validation = st.session_state.get("validation_result")
    pred_df = st.session_state.get("pred_df")
    if validation is not None and pred_df is not None:
        render_origin_banner(st.session_state.get("source_name"), st.session_state.get("data_origin"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows Uploaded", f"{validation.rows_before:,}")
        m2.metric("Rows After Cleaning", f"{validation.rows_after:,}")
        m3.metric("Corrupt Rows Dropped", f"{validation.dropped_rows:,}")
        m4.metric("Missing Cells Imputed", f"{sum(validation.imputed_counts.values()):,}")

        for w in validation.warnings:
            st.warning(w)

        if validation.imputed_counts:
            st.info(
                "Missing value imputation summary: "
                + ", ".join(f"{k}: {v}" for k, v in validation.imputed_counts.items())
            )

        st.subheader("Cleaned Dataset Preview (with AI Predictions)")
        st.dataframe(pred_df.head(100), use_container_width=True, hide_index=True)


def render_prediction_module(pipeline: Any, model_meta: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="cyber-header">
            <h1>🤖 AI Attack Prediction & Model Evaluation</h1>
            <p>Random Forest predictions strictly constrained to trained classes, confidence scoring, single-flow inspector, and held-out test metrics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_pred, tab_inspect, tab_eval = st.tabs(
        ["Batch Predictions", "Single-Flow Simulator / Inspector", "Model Metrics & Retraining"]
    )

    with tab_pred:
        if _require_analyzed_data():
            render_origin_banner(st.session_state.get("source_name"), st.session_state.get("data_origin"))
            pred_df: pd.DataFrame = st.session_state["pred_df"]
            supported = ", ".join(model_meta.get("classes", []))
            st.caption(f"Supported model classes (`pipeline.classes_`): **{supported}**")

            atk_filter = st.multiselect(
                "Filter by Predicted Class",
                options=sorted(pred_df["predicted_attack_type"].unique().tolist()),
                default=sorted(pred_df["predicted_attack_type"].unique().tolist()),
            )
            filtered = pred_df[pred_df["predicted_attack_type"].isin(atk_filter)] if atk_filter else pred_df
            display_cols = [
                c
                for c in [
                    "timestamp",
                    "src_ip",
                    "dst_ip",
                    "dst_port",
                    "protocol_type",
                    "service",
                    "flag",
                    "predicted_attack_type",
                    "traffic_category",
                    "confidence",
                    "secondary_prediction",
                    "secondary_confidence",
                    "threat_level",
                ]
                if c in filtered.columns
            ]
            st.dataframe(
                filtered[display_cols].style.map(_style_threat_column, subset=["threat_level"]),
                use_container_width=True,
                hide_index=True,
            )

    with tab_inspect:
        st.subheader("Interactive Flow Inspector (Real Random Forest Inference)")
        st.caption(
            "Adjust network flow features below to test how the trained Random Forest classifier scores a single traffic record."
        )
        with st.form("single_flow_form"):
            c1, c2, c3, c4 = st.columns(4)
            protocol_type = c1.selectbox("protocol_type", ["tcp", "udp", "icmp"])
            service = c2.selectbox("service", ["http", "https", "ssh", "ftp", "dns", "smtp", "private", "other", "eco_i"])
            flag = c3.selectbox("flag", ["SF", "S0", "REJ", "RSTO", "SH"])
            logged_in = c4.selectbox("logged_in", [0, 1], index=1)

            c5, c6, c7, c8 = st.columns(4)
            duration = c5.number_input("duration", min_value=0.0, value=1.5, step=0.5)
            src_bytes = c6.number_input("src_bytes", min_value=0, value=450, step=50)
            dst_bytes = c7.number_input("dst_bytes", min_value=0, value=1200, step=50)
            failed_logins = c8.number_input("failed_logins", min_value=0, value=0, step=1)

            c9, c10, c11, c12 = st.columns(4)
            count = c9.number_input("count", min_value=0, value=12, step=5)
            srv_count = c10.number_input("srv_count", min_value=0, value=10, step=5)
            dst_host_count = c11.number_input("dst_host_count", min_value=0, max_value=255, value=40, step=5)
            dst_host_srv_count = c12.number_input("dst_host_srv_count", min_value=0, max_value=255, value=35, step=5)

            c13, c14, c15, c16 = st.columns(4)
            serror_rate = c13.slider("serror_rate", 0.0, 1.0, 0.02, 0.02)
            rerror_rate = c14.slider("rerror_rate", 0.0, 1.0, 0.02, 0.02)
            same_srv_rate = c15.slider("same_srv_rate", 0.0, 1.0, 0.95, 0.05)
            diff_srv_rate = c16.slider("diff_srv_rate", 0.0, 1.0, 0.05, 0.05)

            c17, c18, c19 = st.columns(3)
            dst_host_same_srv_rate = c17.slider("dst_host_same_srv_rate", 0.0, 1.0, 0.90, 0.05)
            dst_host_diff_srv_rate = c18.slider("dst_host_diff_srv_rate", 0.0, 1.0, 0.04, 0.02)
            num_compromised = c19.number_input("num_compromised", min_value=0, value=0, step=1)

            submitted = st.form_submit_button("Predict Single Flow")

        if submitted:
            row_df = pd.DataFrame(
                [
                    {
                        "duration": duration,
                        "src_bytes": src_bytes,
                        "dst_bytes": dst_bytes,
                        "count": count,
                        "srv_count": srv_count,
                        "serror_rate": serror_rate,
                        "rerror_rate": rerror_rate,
                        "same_srv_rate": same_srv_rate,
                        "diff_srv_rate": diff_srv_rate,
                        "dst_host_count": dst_host_count,
                        "dst_host_srv_count": dst_host_srv_count,
                        "dst_host_same_srv_rate": dst_host_same_srv_rate,
                        "dst_host_diff_srv_rate": dst_host_diff_srv_rate,
                        "failed_logins": failed_logins,
                        "logged_in": logged_in,
                        "num_compromised": num_compromised,
                        "protocol_type": protocol_type,
                        "service": service,
                        "flag": flag,
                    }
                ]
            )
            single_pred = classify_threat_levels(predict_traffic(row_df, pipeline))
            probas = pipeline.predict_proba(row_df[REQUIRED_FEATURE_COLUMNS])[0]
            classes = list(pipeline.classes_)

            r = single_pred.iloc[0]
            st.markdown(
                f"**Predicted Class:** `{r['predicted_attack_type']}` | "
                f"**Threat Level:** `{r['threat_level']}` | "
                f"**Confidence:** `{r['confidence']:.2%}`"
            )
            st.caption(r["threat_reason"])

            prob_fig = go.Figure(
                go.Bar(
                    x=classes,
                    y=[round(float(p) * 100, 2) for p in probas],
                    marker=dict(color=COLORS["cyan"]),
                    text=[f"{p:.1%}" for p in probas],
                    textposition="auto",
                )
            )
            prob_fig.update_layout(
                title="Per-Class Probability Distribution (%)",
                paper_bgcolor="rgba(15, 28, 51, 0.85)",
                plot_bgcolor="rgba(7, 13, 25, 0.65)",
                font=dict(color=COLORS["text_primary"]),
                height=310,
                yaxis_title="Probability (%)",
            )
            st.plotly_chart(prob_fig, use_container_width=True)

    with tab_eval:
        st.subheader("Trained Random Forest Performance (Leakage-Free Held-Out Test Split)")
        st.caption(
            f"Dataset Origin: **{model_meta.get('dataset_source')}** | "
            f"Trained: `{model_meta.get('trained_at')}` | "
            f"Train: `{model_meta.get('train_samples'):,}` / Test: `{model_meta.get('test_samples'):,}`"
        )
        m = model_meta.get("metrics", {})
        ec = st.columns(4)
        ec[0].metric("Test Accuracy", f"{m.get('accuracy', 0.0):.2%}")
        ec[1].metric("Precision (Weighted)", f"{m.get('precision_weighted', 0.0):.2%}")
        ec[2].metric("Recall (Weighted)", f"{m.get('recall_weighted', 0.0):.2%}")
        ec[3].metric("F1-Score (Weighted)", f"{m.get('f1_weighted', 0.0):.2%}")

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(
                plot_confusion_matrix(model_meta["confusion_matrix"], model_meta["classes"]),
                use_container_width=True,
            )
        with g2:
            st.plotly_chart(
                plot_feature_importance(model_meta["feature_importances"]),
                use_container_width=True,
            )

        with st.expander("Detailed Per-Class Classification Report"):
            rep_df = pd.DataFrame(model_meta["classification_report"]).transpose().round(4)
            st.dataframe(rep_df, use_container_width=True)

        st.markdown("---")
        st.subheader("Retrain Model on a Custom Labelled CSV")
        st.caption(
            f"Upload a labelled CSV containing the 19 required features plus `{TARGET_COLUMN}`. "
            "Preprocessing (imputation, scaling, one-hot encoding) is fit strictly on the training split to prevent data leakage."
        )
        train_file = st.file_uploader("Upload Labelled Training CSV", type=["csv"], key="retrain_uploader")
        if train_file is not None and st.button("Train & Save New Random Forest Model"):
            try:
                custom_df = pd.read_csv(train_file)
                with st.spinner("Training Random Forest classifier on strict train/test split..."):
                    new_pipe, new_meta = train_and_evaluate(
                        custom_df,
                        dataset_source=f"User Labelled Dataset: {train_file.name}",
                        save_artifacts=True,
                    )
                st.cache_resource.clear()
                st.success(
                    f"Model retrained successfully! Held-out Test Accuracy: {new_meta['metrics']['accuracy']:.2%}"
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Retraining failed: {exc}")


def render_threat_classification_module() -> None:
    st.markdown(
        """
        <div class="cyber-header">
            <h1>🚦 Threat Level Classification</h1>
            <p>Color-coded risk tiering across LOW, MEDIUM, and HIGH severity classifications.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="alert-card alert-card-low">
                <span class="badge badge-low">LOW THREAT</span>
                <p style="margin:0.5rem 0 0 0;font-size:0.88rem;">Normal baseline traffic with confident benign prediction (&ge; 60%).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="alert-card alert-card-medium">
                <span class="badge badge-medium">MEDIUM THREAT</span>
                <p style="margin:0.5rem 0 0 0;font-size:0.88rem;">Suspicious reconnaissance (Port Scanning, Probe) or moderate-confidence anomalies.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="alert-card alert-card-high">
                <span class="badge badge-high">HIGH THREAT</span>
                <p style="margin:0.5rem 0 0 0;font-size:0.88rem;">Serious detected threats (DoS, DDoS, Brute Force) or compromised indicators.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not _require_analyzed_data():
        return

    render_origin_banner(st.session_state.get("source_name"), st.session_state.get("data_origin"))
    pred_df: pd.DataFrame = st.session_state["pred_df"]
    kpis = st.session_state["kpis"]

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("HIGH Threats", f"{kpis['high_count']:,}", COLORS["high"])
    with k2:
        render_kpi_card("MEDIUM Threats", f"{kpis['medium_count']:,}", COLORS["medium"])
    with k3:
        render_kpi_card("LOW Threats", f"{kpis['low_count']:,}", COLORS["low"])

    selected_levels = st.multiselect(
        "Filter Threat Levels",
        options=["HIGH", "MEDIUM", "LOW"],
        default=["HIGH", "MEDIUM", "LOW"],
    )
    view_df = pred_df[pred_df["threat_level"].isin(selected_levels)] if selected_levels else pred_df
    cols = [
        c
        for c in [
            "timestamp",
            "src_ip",
            "dst_ip",
            "protocol_type",
            "service",
            "predicted_attack_type",
            "confidence",
            "threat_level",
            "threat_reason",
        ]
        if c in view_df.columns
    ]
    st.dataframe(
        view_df[cols].style.map(_style_threat_column, subset=["threat_level"]),
        use_container_width=True,
        hide_index=True,
    )


def render_security_alerts_module() -> None:
    st.markdown(
        """
        <div class="cyber-header">
            <h1>🚨 Security Alerts Center</h1>
            <p>Prioritized SOC alert feed highlighting high-risk attacks, suspicious flows, and mitigation actions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not _require_analyzed_data():
        return

    render_origin_banner(st.session_state.get("source_name"), st.session_state.get("data_origin"))
    pred_df: pd.DataFrame = st.session_state["pred_df"]
    all_alerts = generate_security_alerts(pred_df, include_low=True)

    f1, f2, f3 = st.columns([1.2, 1.2, 1.4])
    threat_filter = f1.multiselect(
        "Threat Level Filter",
        options=["HIGH", "MEDIUM", "LOW"],
        default=["HIGH", "MEDIUM"],
    )
    attack_options = sorted(all_alerts["predicted_attack_type"].unique().tolist())
    attack_filter = f2.multiselect("Attack Type Filter", options=attack_options, default=attack_options)
    search_ip = f3.text_input("Search IP / Service / Alert ID", placeholder="e.g. 45.155 or ssh")

    filtered = all_alerts[
        all_alerts["threat_level"].isin(threat_filter)
        & all_alerts["predicted_attack_type"].isin(attack_filter)
    ]
    if search_ip.strip():
        q = search_ip.strip().lower()
        mask = filtered.astype(str).apply(lambda col: col.str.lower().str.contains(q, na=False)).any(axis=1)
        filtered = filtered[mask]

    st.caption(f"Showing **{len(filtered):,}** matching alert(s).")

    high_alerts = filtered[filtered["threat_level"] == "HIGH"]
    if not high_alerts.empty:
        st.subheader("🔴 Highlighted High-Priority Alerts")
        for row in high_alerts.head(5).itertuples(index=False):
            st.markdown(
                f"""
                <div class="alert-card alert-card-high">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                        <div>
                            <span class="badge badge-high">HIGH PRIORITY</span>
                            <strong style="margin-left:8px;">{row.alert_id} — {row.predicted_attack_type}</strong>
                            <span style="color:{COLORS['text_secondary']};margin-left:8px;">Confidence: {row.confidence:.1%}</span>
                        </div>
                        <span style="color:{COLORS['text_secondary']};font-size:0.84rem;">🕒 {row.timestamp}</span>
                    </div>
                    <div style="margin-top:0.45rem;font-size:0.87rem;color:{COLORS['text_primary']};">
                        Source: <code>{getattr(row, 'src_ip', 'N/A')}</code> → Target: <code>{getattr(row, 'dst_ip', 'N/A')}:{getattr(row, 'dst_port', 0)}</code>
                        ({row.protocol_type}/{row.service})
                    </div>
                    <div style="margin-top:0.35rem;font-size:0.84rem;color:{COLORS['text_secondary']};">
                        <strong>Action:</strong> {row.recommended_action}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Full Filtered Alert Feed")
    if filtered.empty:
        st.info("No alerts match the current filter selection.")
    else:
        st.dataframe(
            filtered.style.map(_style_threat_column, subset=["threat_level"]),
            use_container_width=True,
            hide_index=True,
        )


def render_analytics_module() -> None:
    st.markdown(
        """
        <div class="cyber-header">
            <h1>📊 Attack Analytics</h1>
            <p>Interactive visualizations of attack distribution, threat severity, temporal trends, and flow characteristics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not _require_analyzed_data():
        return

    render_origin_banner(st.session_state.get("source_name"), st.session_state.get("data_origin"))
    pred_df: pd.DataFrame = st.session_state["pred_df"]

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        st.plotly_chart(plot_normal_vs_attack(pred_df), use_container_width=True)
    with r1_c2:
        st.plotly_chart(plot_attack_type_distribution(pred_df), use_container_width=True)

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        st.plotly_chart(plot_threat_level_distribution(pred_df), use_container_width=True)
    with r2_c2:
        st.plotly_chart(plot_attack_trends(pred_df), use_container_width=True)

    r3_c1, r3_c2 = st.columns([1.4, 1.0])
    with r3_c1:
        st.plotly_chart(plot_network_traffic_analysis(pred_df), use_container_width=True)
    with r3_c2:
        st.plotly_chart(plot_protocol_service_breakdown(pred_df), use_container_width=True)


def render_history_module() -> None:
    st.markdown(
        """
        <div class="cyber-header">
            <h1>🕒 Prediction History (SQLite Storage)</h1>
            <p>Persistent log of all past prediction batches and record-level detections with filtering and CSV export.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    runs_df = get_prediction_runs()
    if runs_df.empty:
        st.info("No prediction history saved yet. Analyze a CSV or sample dataset to record runs.")
        return

    st.subheader("Saved Prediction Batches")
    st.dataframe(runs_df, use_container_width=True, hide_index=True)

    st.subheader("Record-Level Prediction History")
    f1, f2, f3, f4 = st.columns([1, 1, 1, 1])
    threat_opt = f1.selectbox("Filter by Threat Level", ["All", "HIGH", "MEDIUM", "LOW"])

    all_hist_sample = get_prediction_history(limit=5000)
    atk_opts = ["All"] + sorted(all_hist_sample["predicted_attack_type"].dropna().unique().tolist())
    atk_opt = f2.selectbox("Filter by Attack Type", atk_opts)

    run_opts = ["All"] + [str(r) for r in runs_df["run_id"].tolist()]
    run_opt = f3.selectbox("Filter by Run ID", run_opts)
    row_limit = f4.number_input("Max Rows", min_value=50, max_value=10000, value=1000, step=100)

    selected_run_id = int(run_opt) if run_opt != "All" else None
    hist_df = get_prediction_history(
        threat_level=threat_opt,
        attack_type=atk_opt,
        run_id=selected_run_id,
        limit=int(row_limit),
    )

    st.caption(f"Displaying **{len(hist_df):,}** historical record(s).")
    if not hist_df.empty:
        st.dataframe(
            hist_df.style.map(_style_threat_column, subset=["threat_level"]),
            use_container_width=True,
            hide_index=True,
        )

        c_exp, c_clr = st.columns([1.5, 1.0])
        with c_exp:
            st.download_button(
                "⬇️ Export Filtered History CSV",
                data=hist_df.to_csv(index=False).encode("utf-8"),
                file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )
        with c_clr:
            if st.button("🗑️ Clear Prediction History"):
                clear_prediction_history()
                st.success("Prediction history cleared.")
                st.rerun()


def render_reports_module(model_meta: dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="cyber-header">
            <h1>📄 Reports & CSV Export</h1>
            <p>Generate and download executive cybersecurity summaries, threat breakdowns, and detailed prediction logs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not _require_analyzed_data():
        return

    render_origin_banner(st.session_state.get("source_name"), st.session_state.get("data_origin"))
    pred_df: pd.DataFrame = st.session_state["pred_df"]
    kpis = st.session_state["kpis"]
    source_name = st.session_state.get("source_name", "unknown.csv")
    data_origin = st.session_state.get("data_origin", "Trained RF Model")

    summary_df = build_summary_report_df(
        kpis=kpis,
        pred_df=pred_df,
        source_name=source_name,
        data_origin=data_origin,
        model_meta=model_meta,
    )

    st.subheader("Executive Report Preview")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "⬇️ Download Summary Report (CSV)",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name=f"cyber_summary_report_{ts_tag}.csv",
            mime="text/csv",
        )
    with d2:
        st.download_button(
            "⬇️ Download Full Predictions (CSV)",
            data=build_detailed_predictions_csv(pred_df),
            file_name=f"cyber_detailed_predictions_{ts_tag}.csv",
            mime="text/csv",
        )
    with d3:
        alerts_df = st.session_state.get("alerts_df", pd.DataFrame())
        st.download_button(
            "⬇️ Download Security Alerts (CSV)",
            data=alerts_df.to_csv(index=False).encode("utf-8"),
            file_name=f"cyber_security_alerts_{ts_tag}.csv",
            mime="text/csv",
            disabled=alerts_df.empty,
        )
