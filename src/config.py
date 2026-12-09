"""Configuration, schema definitions, and cybersecurity theme constants."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

TRAIN_DATASET_PATH = DATA_DIR / "network_traffic_dataset.csv"
SAMPLE_TRAFFIC_PATH = DATA_DIR / "sample_network_traffic.csv"
SAMPLE_MIXED_PATH = DATA_DIR / "sample_mixed_attack_logs.csv"
MODEL_PATH = MODELS_DIR / "rf_cyber_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
DB_PATH = DATA_DIR / "cyber_predictions.db"

# Features expected by the Random Forest model
NUMERIC_FEATURES = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "count",
    "srv_count",
    "serror_rate",
    "rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "failed_logins",
    "logged_in",
    "num_compromised",
]

CATEGORICAL_FEATURES = [
    "protocol_type",
    "service",
    "flag",
]

REQUIRED_FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Optional contextual columns preserved for display, alerts, trends, and reporting
OPTIONAL_CONTEXT_COLUMNS = [
    "timestamp",
    "src_ip",
    "dst_ip",
    "dst_port",
]

TARGET_COLUMN = "attack_type"

# Attack classes generated in the benchmark training dataset
SUPPORTED_ATTACK_TYPES = [
    "Normal",
    "DoS",
    "DDoS",
    "Port Scanning",
    "Brute Force",
    "Probe",
]

# Threat classification mapping & thresholds
HIGH_SEVERITY_ATTACKS = {"DoS", "DDoS", "Brute Force"}
MEDIUM_SEVERITY_ATTACKS = {"Port Scanning", "Probe"}

THREAT_LEVEL_ORDER = ["HIGH", "MEDIUM", "LOW"]

# Dark Navy Cybersecurity Color Palette
COLORS = {
    "bg_primary": "#070d19",
    "bg_card": "#0f1c33",
    "bg_card_alt": "#132342",
    "border": "#1e3a5f",
    "blue": "#3b82f6",
    "cyan": "#06b6d4",
    "cyan_bright": "#22d3ee",
    "text_primary": "#f1f5f9",
    "text_secondary": "#94a3b8",
    "high": "#ef4444",
    "medium": "#f59e0b",
    "low": "#10b981",
}

THREAT_COLORS = {
    "HIGH": COLORS["high"],
    "MEDIUM": COLORS["medium"],
    "LOW": COLORS["low"],
}

FEATURE_DESCRIPTIONS = {
    "duration": "Connection duration in seconds",
    "protocol_type": "Transport protocol (tcp, udp, icmp)",
    "service": "Destination network service (http, ssh, ftp, dns, smtp, etc.)",
    "flag": "Connection state flag (SF, S0, REJ, RSTO, SH, etc.)",
    "src_bytes": "Bytes sent from source to destination",
    "dst_bytes": "Bytes sent from destination to source",
    "count": "Connections to the same host in past 2 seconds",
    "srv_count": "Connections to the same service in past 2 seconds",
    "serror_rate": "Fraction of connections with SYN errors (0.0 - 1.0)",
    "rerror_rate": "Fraction of connections with REJ errors (0.0 - 1.0)",
    "same_srv_rate": "Fraction of connections to the same service (0.0 - 1.0)",
    "diff_srv_rate": "Fraction of connections to different services (0.0 - 1.0)",
    "dst_host_count": "Destination host connection count (0 - 255)",
    "dst_host_srv_count": "Destination host same-service count (0 - 255)",
    "dst_host_same_srv_rate": "Destination host same-service rate (0.0 - 1.0)",
    "dst_host_diff_srv_rate": "Destination host different-service rate (0.0 - 1.0)",
    "failed_logins": "Number of failed login attempts",
    "logged_in": "1 if successfully logged in, 0 otherwise",
    "num_compromised": "Number of compromised condition indicators",
}
