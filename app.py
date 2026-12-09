"""Main Streamlit application entry point for AI-Based Cyber Attack Prediction Dashboard."""

from __future__ import annotations

import streamlit as st

from src.ml_model import ensure_model_ready
from src.storage import init_db
from src.ui_components import (
    inject_cyber_css,
    render_analytics_module,
    render_history_module,
    render_home_dashboard,
    render_prediction_module,
    render_reports_module,
    render_security_alerts_module,
    render_threat_classification_module,
    render_upload_module,
)

st.set_page_config(
    page_title="AI Cyber Attack Prediction Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading trained Random Forest cyber model...")
def get_model_artifacts():
    return ensure_model_ready()


def main() -> None:
    inject_cyber_css()
    init_db()
    pipeline, model_meta = get_model_artifacts()

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.4rem 0 0.8rem 0;">
                <h2 style="margin:0;color:#22d3ee;font-size:1.25rem;">🛡️ CyberShield AI</h2>
                <p style="margin:0.2rem 0 0 0;color:#94a3b8;font-size:0.8rem;">
                    Random Forest Threat Detection
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "Home Dashboard",
                "Upload Network Data",
                "AI Attack Prediction",
                "Threat Level Classification",
                "Security Alerts",
                "Attack Analytics",
                "Prediction History",
                "Reports",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        m = model_meta.get("metrics", {})
        st.markdown("**Model Telemetry**")
        st.caption(f"Classifier: `{model_meta.get('model_type', 'RandomForest')}`")
        st.caption(f"Test Accuracy: `{m.get('accuracy', 0.0):.2%}`")
        st.caption(f"F1-Score (wt): `{m.get('f1_weighted', 0.0):.2%}`")
        st.caption(f"Classes: `{len(model_meta.get('classes', []))}`")

        if st.session_state.get("kpis"):
            k = st.session_state["kpis"]
            st.markdown("---")
            st.markdown("**Active Scan Status**")
            st.caption(f"Records: `{k['total_records']:,}` | Attacks: `{k['attack_count']:,}`")
            st.caption(f"🔴 High: `{k['high_count']}` | 🟡 Med: `{k['medium_count']}` | 🟢 Low: `{k['low_count']}`")

    if page == "Home Dashboard":
        render_home_dashboard(pipeline, model_meta)
    elif page == "Upload Network Data":
        render_upload_module(pipeline)
    elif page == "AI Attack Prediction":
        render_prediction_module(pipeline, model_meta)
    elif page == "Threat Level Classification":
        render_threat_classification_module()
    elif page == "Security Alerts":
        render_security_alerts_module()
    elif page == "Attack Analytics":
        render_analytics_module()
    elif page == "Prediction History":
        render_history_module()
    elif page == "Reports":
        render_reports_module(model_meta)


if __name__ == "__main__":
    main()
