"""Automated tests for preprocessing, ML training/inference, threat engine, and storage."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import REQUIRED_FEATURE_COLUMNS, SAMPLE_TRAFFIC_PATH, TARGET_COLUMN
from src.dataset_generator import generate_sample_csvs, generate_training_dataset
from src.ml_model import predict_traffic, train_and_evaluate
from src.preprocessing import validate_and_clean_dataframe
from src.reports import build_summary_report_df
from src.storage import get_prediction_history, get_prediction_runs, save_prediction_run
from src.threat_engine import classify_threat_levels, compute_dashboard_kpis, generate_security_alerts


def test_validation_rejects_empty_and_missing_columns():
    empty_res = validate_and_clean_dataframe(pd.DataFrame())
    assert not empty_res.is_valid

    bad_df = pd.DataFrame({"duration": [1.0, 2.0], "protocol_type": ["tcp", "udp"]})
    bad_res = validate_and_clean_dataframe(bad_df)
    assert not bad_res.is_valid
    assert len(bad_res.missing_columns) > 0


def test_missing_value_cleaning_and_imputation(tmp_path: Path):
    _, _ = generate_sample_csvs()
    df = pd.read_csv(SAMPLE_TRAFFIC_PATH)
    assert df[REQUIRED_FEATURE_COLUMNS].isna().sum().sum() > 0

    res = validate_and_clean_dataframe(df)
    assert res.is_valid
    assert res.cleaned_df is not None
    assert res.cleaned_df[REQUIRED_FEATURE_COLUMNS].isna().sum().sum() == 0
    assert sum(res.imputed_counts.values()) > 0


def test_leakage_free_training_prediction_and_storage(tmp_path: Path):
    train_csv = tmp_path / "train.csv"
    df_train = generate_training_dataset(output_path=train_csv, seed=7)

    # Inject a few missing values in training dataset to ensure pipeline imputer handles them
    df_train.loc[0, "dst_bytes"] = np.nan
    df_train.loc[5, "service"] = np.nan

    pipeline, metadata = train_and_evaluate(
        df_train,
        test_size=0.2,
        random_state=7,
        n_estimators=40,
        save_artifacts=False,
    )

    assert metadata["train_samples"] + metadata["test_samples"] == len(df_train)
    assert 0.85 <= metadata["metrics"]["accuracy"] <= 1.0
    assert len(metadata["confusion_matrix"]) == len(metadata["classes"])

    # Validate inference strictly uses trained classes
    test_sample = df_train.drop(columns=[TARGET_COLUMN]).head(50)
    cleaned = validate_and_clean_dataframe(test_sample).cleaned_df
    assert cleaned is not None

    preds = predict_traffic(cleaned, pipeline)
    assert set(preds["predicted_attack_type"].unique()).issubset(set(pipeline.classes_))

    classified = classify_threat_levels(preds)
    assert set(classified["threat_level"].unique()).issubset({"HIGH", "MEDIUM", "LOW"})

    kpis = compute_dashboard_kpis(classified)
    assert kpis["total_records"] == 50
    assert kpis["normal_count"] + kpis["attack_count"] == 50
    assert kpis["high_count"] + kpis["medium_count"] + kpis["low_count"] == 50

    alerts = generate_security_alerts(classified, include_low=False)
    if kpis["high_count"] + kpis["medium_count"] > 0:
        assert not alerts.empty

    db_path = tmp_path / "test_history.db"
    run_id = save_prediction_run(
        classified,
        kpis=kpis,
        source_name="unit_test.csv",
        data_origin="Unit Test",
        db_path=db_path,
    )
    runs = get_prediction_runs(db_path=db_path)
    assert len(runs) == 1
    assert int(runs.iloc[0]["run_id"]) == run_id

    hist = get_prediction_history(db_path=db_path)
    assert len(hist) == 50

    report_df = build_summary_report_df(
        kpis=kpis,
        pred_df=classified,
        source_name="unit_test.csv",
        data_origin="Unit Test",
        model_meta=metadata,
    )
    assert not report_df.empty


def test_all_charts_and_end_to_end_sample_workflows(tmp_path: Path):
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
    from src.config import SAMPLE_MIXED_PATH
    from src.ml_model import ensure_model_ready

    generate_sample_csvs()
    pipeline, meta = ensure_model_ready()

    for csv_path in [SAMPLE_TRAFFIC_PATH, SAMPLE_MIXED_PATH]:
        raw = pd.read_csv(csv_path)
        val = validate_and_clean_dataframe(raw)
        assert val.is_valid and val.cleaned_df is not None

        preds = predict_traffic(val.cleaned_df, pipeline)
        classified = classify_threat_levels(preds)
        kpis = compute_dashboard_kpis(classified)
        alerts = generate_security_alerts(classified, include_low=False)

        assert kpis["total_records"] == len(val.cleaned_df)
        assert set(classified["predicted_attack_type"].unique()).issubset(set(pipeline.classes_))
        assert not alerts.empty

        # Verify every Plotly chart builds cleanly with data
        assert len(plot_normal_vs_attack(classified).data) >= 1
        assert len(plot_attack_type_distribution(classified).data) >= 1
        assert len(plot_threat_level_distribution(classified).data) >= 1
        assert len(plot_attack_trends(classified).data) >= 1
        assert len(plot_network_traffic_analysis(classified).data) >= 1
        assert len(plot_protocol_service_breakdown(classified).data) >= 1

    assert len(plot_confusion_matrix(meta["confusion_matrix"], meta["classes"]).data) >= 1
    assert len(plot_feature_importance(meta["feature_importances"]).data) >= 1


