"""Synthetic cybersecurity dataset generator modeled on NSL-KDD / CIC-IDS2017 flow features.

Generates:
1. Labelled training dataset (`data/network_traffic_dataset.csv`) with 6 classes:
   Normal, DoS, DDoS, Port Scanning, Brute Force, Probe.
2. Unlabelled sample CSV files for dashboard testing (`sample_network_traffic.csv`
   and `sample_mixed_attack_logs.csv`).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    SAMPLE_MIXED_PATH,
    SAMPLE_TRAFFIC_PATH,
    TARGET_COLUMN,
    TRAIN_DATASET_PATH,
)


def _random_ips(rng: np.random.Generator, count: int, pool: list[str] | None = None) -> list[str]:
    if pool is not None:
        return list(rng.choice(pool, size=count))
    oct1 = rng.choice([10, 172, 192, 45, 103, 185, 203], size=count)
    oct2 = rng.integers(1, 254, size=count)
    oct3 = rng.integers(1, 254, size=count)
    oct4 = rng.integers(2, 254, size=count)
    return [f"{a}.{b}.{c}.{d}" for a, b, c, d in zip(oct1, oct2, oct3, oct4)]


def _generate_class_rows(
    attack_type: str,
    n_rows: int,
    rng: np.random.Generator,
    base_time: datetime,
) -> pd.DataFrame:
    """Generate realistic flow records for a given traffic/attack category."""
    timestamps = [
        (base_time + timedelta(seconds=int(s))).strftime("%Y-%m-%d %H:%M:%S")
        for s in np.sort(rng.integers(0, 86400, size=n_rows))
    ]
    internal_servers = ["10.0.1.10", "10.0.1.22", "10.0.2.15", "192.168.10.5", "172.16.0.8"]
    dst_ips = list(rng.choice(internal_servers, size=n_rows))

    if attack_type == "Normal":
        protocol = rng.choice(["tcp", "udp", "icmp"], size=n_rows, p=[0.74, 0.22, 0.04])
        service = rng.choice(
            ["http", "https", "dns", "smtp", "ssh", "ftp"],
            size=n_rows,
            p=[0.35, 0.25, 0.20, 0.08, 0.07, 0.05],
        )
        flag = rng.choice(["SF", "S0", "REJ"], size=n_rows, p=[0.90, 0.05, 0.05])
        duration = rng.exponential(scale=12.0, size=n_rows).round(2)
        src_bytes = rng.lognormal(mean=6.4, sigma=1.1, size=n_rows).astype(int)
        dst_bytes = rng.lognormal(mean=7.2, sigma=1.2, size=n_rows).astype(int)
        count = rng.integers(1, 35, size=n_rows)
        srv_count = np.clip(count - rng.integers(0, 6, size=n_rows), 1, None)
        serror_rate = np.clip(rng.normal(0.02, 0.03, size=n_rows), 0.0, 0.35).round(3)
        rerror_rate = np.clip(rng.normal(0.02, 0.03, size=n_rows), 0.0, 0.30).round(3)
        same_srv_rate = np.clip(rng.normal(0.92, 0.08, size=n_rows), 0.40, 1.0).round(3)
        diff_srv_rate = np.clip(1.0 - same_srv_rate + rng.normal(0.0, 0.02, size=n_rows), 0.0, 0.5).round(3)
        dst_host_count = rng.integers(5, 140, size=n_rows)
        dst_host_srv_count = np.clip(dst_host_count - rng.integers(0, 20, size=n_rows), 1, 255)
        dst_host_same_srv_rate = np.clip(rng.normal(0.88, 0.10, size=n_rows), 0.35, 1.0).round(3)
        dst_host_diff_srv_rate = np.clip(rng.normal(0.04, 0.04, size=n_rows), 0.0, 0.35).round(3)
        failed_logins = rng.choice([0, 1], size=n_rows, p=[0.96, 0.04])
        logged_in = np.where(np.isin(service, ["http", "https", "ssh", "ftp"]), rng.choice([0, 1], size=n_rows, p=[0.25, 0.75]), 0)
        num_compromised = np.zeros(n_rows, dtype=int)
        src_ips = _random_ips(rng, n_rows, pool=["192.168.1.14", "192.168.1.25", "192.168.1.48", "10.0.5.19", "10.0.5.33", "10.0.5.71"])

    elif attack_type == "DoS":
        protocol = rng.choice(["tcp", "icmp", "udp"], size=n_rows, p=[0.72, 0.20, 0.08])
        service = rng.choice(["http", "private", "ecr_i", "smtp"], size=n_rows, p=[0.48, 0.25, 0.17, 0.10])
        flag = rng.choice(["S0", "SF", "REJ", "RSTO"], size=n_rows, p=[0.68, 0.16, 0.10, 0.06])
        duration = rng.exponential(scale=1.8, size=n_rows).round(2)
        src_bytes = np.where(flag == "S0", rng.integers(0, 180, size=n_rows), rng.lognormal(mean=8.2, sigma=0.9, size=n_rows).astype(int))
        dst_bytes = np.where(flag == "S0", np.zeros(n_rows, dtype=int), rng.integers(0, 600, size=n_rows))
        count = rng.integers(95, 360, size=n_rows)
        srv_count = np.clip((count * rng.uniform(0.75, 1.0, size=n_rows)).astype(int), 20, 511)
        serror_rate = np.where(flag == "S0", np.clip(rng.normal(0.88, 0.09, size=n_rows), 0.45, 1.0), np.clip(rng.normal(0.25, 0.15, size=n_rows), 0.0, 0.85)).round(3)
        rerror_rate = np.clip(rng.normal(0.06, 0.06, size=n_rows), 0.0, 0.5).round(3)
        same_srv_rate = np.clip(rng.normal(0.89, 0.11, size=n_rows), 0.4, 1.0).round(3)
        diff_srv_rate = np.clip(rng.normal(0.07, 0.06, size=n_rows), 0.0, 0.35).round(3)
        dst_host_count = rng.integers(140, 255, size=n_rows)
        dst_host_srv_count = np.clip(dst_host_count - rng.integers(0, 35, size=n_rows), 30, 255)
        dst_host_same_srv_rate = np.clip(rng.normal(0.85, 0.12, size=n_rows), 0.35, 1.0).round(3)
        dst_host_diff_srv_rate = np.clip(rng.normal(0.06, 0.05, size=n_rows), 0.0, 0.35).round(3)
        failed_logins = np.zeros(n_rows, dtype=int)
        logged_in = rng.choice([0, 1], size=n_rows, p=[0.90, 0.10])
        num_compromised = rng.choice([0, 1], size=n_rows, p=[0.93, 0.07])
        src_ips = _random_ips(rng, n_rows, pool=["45.155.205.91", "185.220.101.4", "103.145.13.77"])

    elif attack_type == "DDoS":
        protocol = rng.choice(["tcp", "udp"], size=n_rows, p=[0.65, 0.35])
        service = rng.choice(["http", "https", "dns", "private"], size=n_rows, p=[0.45, 0.20, 0.25, 0.10])
        flag = rng.choice(["S0", "SF", "REJ"], size=n_rows, p=[0.52, 0.38, 0.10])
        duration = rng.exponential(scale=0.9, size=n_rows).round(2)
        src_bytes = rng.lognormal(mean=7.6, sigma=1.1, size=n_rows).astype(int)
        dst_bytes = rng.integers(0, 350, size=n_rows)
        count = rng.integers(260, 512, size=n_rows)
        srv_count = np.clip((count * rng.uniform(0.85, 1.0, size=n_rows)).astype(int), 180, 512)
        serror_rate = np.clip(rng.normal(0.55, 0.25, size=n_rows), 0.05, 1.0).round(3)
        rerror_rate = np.clip(rng.normal(0.08, 0.08, size=n_rows), 0.0, 0.45).round(3)
        same_srv_rate = np.clip(rng.normal(0.95, 0.05, size=n_rows), 0.65, 1.0).round(3)
        diff_srv_rate = np.clip(rng.normal(0.03, 0.03, size=n_rows), 0.0, 0.2).round(3)
        dst_host_count = rng.integers(220, 256, size=n_rows)
        dst_host_srv_count = rng.integers(200, 256, size=n_rows)
        dst_host_same_srv_rate = np.clip(rng.normal(0.94, 0.06, size=n_rows), 0.65, 1.0).round(3)
        dst_host_diff_srv_rate = np.clip(rng.normal(0.03, 0.03, size=n_rows), 0.0, 0.2).round(3)
        failed_logins = np.zeros(n_rows, dtype=int)
        logged_in = np.zeros(n_rows, dtype=int)
        num_compromised = rng.choice([0, 1], size=n_rows, p=[0.96, 0.04])
        src_ips = _random_ips(rng, n_rows)  # Distributed botnet sources

    elif attack_type == "Port Scanning":
        protocol = rng.choice(["tcp", "udp"], size=n_rows, p=[0.88, 0.12])
        service = rng.choice(["private", "other", "http", "ssh", "ftp", "telnet"], size=n_rows, p=[0.38, 0.26, 0.12, 0.10, 0.07, 0.07])
        flag = rng.choice(["REJ", "RSTO", "S0", "SH"], size=n_rows, p=[0.42, 0.24, 0.24, 0.10])
        duration = rng.exponential(scale=0.35, size=n_rows).round(2)
        src_bytes = rng.integers(0, 120, size=n_rows)
        dst_bytes = np.zeros(n_rows, dtype=int)
        count = rng.integers(35, 220, size=n_rows)
        srv_count = rng.integers(1, 14, size=n_rows)
        serror_rate = np.clip(rng.normal(0.32, 0.22, size=n_rows), 0.0, 0.95).round(3)
        rerror_rate = np.clip(rng.normal(0.58, 0.22, size=n_rows), 0.1, 1.0).round(3)
        same_srv_rate = np.clip(rng.normal(0.12, 0.09, size=n_rows), 0.0, 0.45).round(3)
        diff_srv_rate = np.clip(rng.normal(0.84, 0.11, size=n_rows), 0.45, 1.0).round(3)
        dst_host_count = rng.integers(120, 255, size=n_rows)
        dst_host_srv_count = rng.integers(1, 20, size=n_rows)
        dst_host_same_srv_rate = np.clip(rng.normal(0.11, 0.09, size=n_rows), 0.0, 0.45).round(3)
        dst_host_diff_srv_rate = np.clip(rng.normal(0.82, 0.12, size=n_rows), 0.40, 1.0).round(3)
        failed_logins = np.zeros(n_rows, dtype=int)
        logged_in = np.zeros(n_rows, dtype=int)
        num_compromised = np.zeros(n_rows, dtype=int)
        src_ips = _random_ips(rng, n_rows, pool=["198.51.100.42", "91.240.118.172", "45.83.220.14"])

    elif attack_type == "Brute Force":
        protocol = np.full(n_rows, "tcp")
        service = rng.choice(["ssh", "ftp", "http", "telnet"], size=n_rows, p=[0.46, 0.22, 0.22, 0.10])
        flag = rng.choice(["SF", "RSTO", "REJ"], size=n_rows, p=[0.56, 0.26, 0.18])
        duration = rng.uniform(1.0, 32.0, size=n_rows).round(2)
        src_bytes = rng.integers(240, 3200, size=n_rows)
        dst_bytes = rng.integers(180, 2800, size=n_rows)
        count = rng.integers(8, 65, size=n_rows)
        srv_count = np.clip(count - rng.integers(0, 5, size=n_rows), 4, 65)
        serror_rate = np.clip(rng.normal(0.08, 0.07, size=n_rows), 0.0, 0.35).round(3)
        rerror_rate = np.clip(rng.normal(0.22, 0.14, size=n_rows), 0.0, 0.65).round(3)
        same_srv_rate = np.clip(rng.normal(0.91, 0.08, size=n_rows), 0.55, 1.0).round(3)
        diff_srv_rate = np.clip(rng.normal(0.06, 0.05, size=n_rows), 0.0, 0.30).round(3)
        dst_host_count = rng.integers(15, 120, size=n_rows)
        dst_host_srv_count = np.clip(dst_host_count - rng.integers(0, 15, size=n_rows), 5, 120)
        dst_host_same_srv_rate = np.clip(rng.normal(0.87, 0.10, size=n_rows), 0.50, 1.0).round(3)
        dst_host_diff_srv_rate = np.clip(rng.normal(0.06, 0.05, size=n_rows), 0.0, 0.30).round(3)
        failed_logins = rng.integers(2, 12, size=n_rows)
        logged_in = rng.choice([0, 1], size=n_rows, p=[0.82, 0.18])
        num_compromised = np.where(logged_in == 1, rng.choice([0, 1, 2], size=n_rows, p=[0.4, 0.45, 0.15]), 0)
        src_ips = _random_ips(rng, n_rows, pool=["118.25.6.39", "185.156.73.54", "222.186.30.112"])

    elif attack_type == "Probe":
        protocol = rng.choice(["icmp", "tcp", "udp"], size=n_rows, p=[0.42, 0.38, 0.20])
        service = rng.choice(["eco_i", "ecr_i", "private", "other", "domain_u"], size=n_rows, p=[0.30, 0.18, 0.24, 0.18, 0.10])
        flag = rng.choice(["SF", "REJ", "S0"], size=n_rows, p=[0.46, 0.34, 0.20])
        duration = rng.exponential(scale=1.1, size=n_rows).round(2)
        src_bytes = rng.integers(8, 420, size=n_rows)
        dst_bytes = rng.integers(0, 260, size=n_rows)
        count = rng.integers(12, 110, size=n_rows)
        srv_count = rng.integers(1, 28, size=n_rows)
        serror_rate = np.clip(rng.normal(0.20, 0.16, size=n_rows), 0.0, 0.85).round(3)
        rerror_rate = np.clip(rng.normal(0.32, 0.18, size=n_rows), 0.0, 0.90).round(3)
        same_srv_rate = np.clip(rng.normal(0.38, 0.20, size=n_rows), 0.05, 0.85).round(3)
        diff_srv_rate = np.clip(rng.normal(0.54, 0.20, size=n_rows), 0.10, 0.95).round(3)
        dst_host_count = rng.integers(60, 255, size=n_rows)
        dst_host_srv_count = rng.integers(4, 55, size=n_rows)
        dst_host_same_srv_rate = np.clip(rng.normal(0.35, 0.18, size=n_rows), 0.02, 0.85).round(3)
        dst_host_diff_srv_rate = np.clip(rng.normal(0.55, 0.19, size=n_rows), 0.10, 0.95).round(3)
        failed_logins = np.zeros(n_rows, dtype=int)
        logged_in = np.zeros(n_rows, dtype=int)
        num_compromised = np.zeros(n_rows, dtype=int)
        src_ips = _random_ips(rng, n_rows, pool=["178.128.23.9", "159.89.114.62", "64.227.18.203"])

    else:
        raise ValueError(f"Unsupported attack_type: {attack_type}")

    service_ports = {
        "http": 80,
        "https": 443,
        "dns": 53,
        "domain_u": 53,
        "smtp": 25,
        "ssh": 22,
        "ftp": 21,
        "telnet": 23,
        "private": 8080,
        "other": 9000,
        "eco_i": 0,
        "ecr_i": 0,
    }
    dst_port = [service_ports.get(s, 8080) for s in service]

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "src_ip": src_ips,
            "dst_ip": dst_ips,
            "dst_port": dst_port,
            "duration": duration,
            "protocol_type": protocol,
            "service": service,
            "flag": flag,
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
            TARGET_COLUMN: attack_type,
        }
    )


def generate_training_dataset(
    output_path: Path = TRAIN_DATASET_PATH,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a 6,000-row labelled cybersecurity dataset for Random Forest training."""
    rng = np.random.default_rng(seed)
    base_time = datetime(2026, 11, 1, 0, 0, 0)
    class_counts = {
        "Normal": 2400,
        "DoS": 900,
        "DDoS": 800,
        "Port Scanning": 700,
        "Brute Force": 600,
        "Probe": 600,
    }
    frames = [
        _generate_class_rows(label, cnt, rng, base_time)
        for label, cnt in class_counts.items()
    ]
    df = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def generate_sample_csvs(seed: int = 99) -> tuple[Path, Path]:
    """Generate realistic unlabelled test CSV files (with minor missing values in one file)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base_time = datetime(2026, 11, 28, 8, 0, 0)

    # Sample 1: Balanced enterprise network capture (250 rows) + minor missing values
    counts_1 = {
        "Normal": 135,
        "DoS": 25,
        "DDoS": 25,
        "Port Scanning": 25,
        "Brute Force": 20,
        "Probe": 20,
    }
    df1 = pd.concat(
        [_generate_class_rows(k, v, rng, base_time) for k, v in counts_1.items()],
        ignore_index=True,
    )
    df1 = df1.drop(columns=[TARGET_COLUMN]).sort_values("timestamp").reset_index(drop=True)
    # Introduce realistic missing sensor values on a few rows to showcase data cleaning
    df1.loc[[7, 42, 118], "dst_bytes"] = np.nan
    df1.loc[[19, 88], "serror_rate"] = np.nan
    df1.loc[[63], "service"] = np.nan
    df1.to_csv(SAMPLE_TRAFFIC_PATH, index=False)

    # Sample 2: Incident-heavy mixed attack logs (420 rows)
    counts_2 = {
        "Normal": 140,
        "DDoS": 95,
        "DoS": 65,
        "Port Scanning": 55,
        "Brute Force": 35,
        "Probe": 30,
    }
    df2 = pd.concat(
        [_generate_class_rows(k, v, rng, base_time + timedelta(hours=6)) for k, v in counts_2.items()],
        ignore_index=True,
    )
    df2 = df2.drop(columns=[TARGET_COLUMN]).sort_values("timestamp").reset_index(drop=True)
    df2.to_csv(SAMPLE_MIXED_PATH, index=False)

    return SAMPLE_TRAFFIC_PATH, SAMPLE_MIXED_PATH


def ensure_datasets_exist() -> None:
    """Ensure training and sample CSV datasets exist on disk."""
    if not TRAIN_DATASET_PATH.exists():
        generate_training_dataset()
    if not SAMPLE_TRAFFIC_PATH.exists() or not SAMPLE_MIXED_PATH.exists():
        generate_sample_csvs()
