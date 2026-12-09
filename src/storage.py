"""SQLite persistence for prediction runs and historical security detections."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd

from src.config import DB_PATH


def _get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create SQLite tables if they do not exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                data_origin TEXT NOT NULL,
                total_records INTEGER NOT NULL,
                normal_count INTEGER NOT NULL,
                attack_count INTEGER NOT NULL,
                high_count INTEGER NOT NULL,
                medium_count INTEGER NOT NULL,
                low_count INTEGER NOT NULL,
                attack_pct REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                predicted_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                record_timestamp TEXT,
                src_ip TEXT,
                dst_ip TEXT,
                dst_port INTEGER,
                protocol_type TEXT,
                service TEXT,
                predicted_attack_type TEXT NOT NULL,
                traffic_category TEXT NOT NULL,
                threat_level TEXT NOT NULL,
                confidence REAL NOT NULL,
                threat_reason TEXT,
                FOREIGN KEY (run_id) REFERENCES prediction_runs(run_id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


def save_prediction_run(
    pred_df: pd.DataFrame,
    kpis: dict[str, Any],
    source_name: str,
    data_origin: str,
    db_path: Path = DB_PATH,
) -> int:
    """Persist a prediction batch summary and its individual records to SQLite."""
    init_db(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_runs (
                created_at, source_name, data_origin, total_records,
                normal_count, attack_count, high_count, medium_count,
                low_count, attack_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_str,
                source_name,
                data_origin,
                int(kpis["total_records"]),
                int(kpis["normal_count"]),
                int(kpis["attack_count"]),
                int(kpis["high_count"]),
                int(kpis["medium_count"]),
                int(kpis["low_count"]),
                float(kpis["attack_pct"]),
            ),
        )
        run_id = int(cursor.lastrowid)

        rows_to_insert = []
        for row in pred_df.itertuples(index=False):
            rows_to_insert.append(
                (
                    run_id,
                    now_str,
                    source_name,
                    str(getattr(row, "timestamp", "N/A")),
                    str(getattr(row, "src_ip", "N/A")),
                    str(getattr(row, "dst_ip", "N/A")),
                    int(pd.to_numeric(getattr(row, "dst_port", 0), errors="coerce") or 0),
                    str(getattr(row, "protocol_type", "unknown")),
                    str(getattr(row, "service", "unknown")),
                    str(getattr(row, "predicted_attack_type", "Normal")),
                    str(getattr(row, "traffic_category", "Normal")),
                    str(getattr(row, "threat_level", "LOW")),
                    float(getattr(row, "confidence", 0.0)),
                    str(getattr(row, "threat_reason", "")),
                )
            )

        conn.executemany(
            """
            INSERT INTO prediction_records (
                run_id, predicted_at, source_name, record_timestamp,
                src_ip, dst_ip, dst_port, protocol_type, service,
                predicted_attack_type, traffic_category, threat_level,
                confidence, threat_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        conn.commit()

    return run_id


def get_prediction_runs(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return all saved prediction runs ordered newest first."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM prediction_runs ORDER BY run_id DESC",
            conn,
        )


def get_prediction_history(
    threat_level: str | None = None,
    attack_type: str | None = None,
    run_id: int | None = None,
    limit: int = 2000,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Query historical prediction records with optional filters."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if threat_level and threat_level != "All":
        clauses.append("threat_level = ?")
        params.append(threat_level)
    if attack_type and attack_type != "All":
        clauses.append("predicted_attack_type = ?")
        params.append(attack_type)
    if run_id is not None:
        clauses.append("run_id = ?")
        params.append(int(run_id))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT id, run_id, predicted_at, source_name, record_timestamp,
               src_ip, dst_ip, dst_port, protocol_type, service,
               predicted_attack_type, traffic_category, threat_level,
               confidence, threat_reason
        FROM prediction_records
        {where_sql}
        ORDER BY id DESC
        LIMIT ?
    """
    params.append(int(limit))

    with _get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def clear_prediction_history(db_path: Path = DB_PATH) -> None:
    """Clear all saved runs and historical prediction records."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM prediction_records")
        conn.execute("DELETE FROM prediction_runs")
        conn.commit()
