# AI-Based Cyber Attack Prediction Dashboard

An interactive cybersecurity analytics and threat-prediction application built with **Python, Streamlit, Scikit-learn (Random Forest), Pandas, Plotly, and SQLite**.

## Key Features
- **Home Dashboard**: Live KPIs for Total Network Records, Normal Traffic Count, Detected Attacks, High/Medium/Low Threat Counts, and Attack Detection Percentage.
- **Upload Network Data**: CSV upload with schema validation, missing-value analysis & imputation, corrupt-row filtering, and included realistic sample CSVs for testing.
- **AI Attack Prediction**: Leakage-free Scikit-learn `Pipeline` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder` + `RandomForestClassifier`) predicting `Normal`, `DoS`, `DDoS`, `Port Scanning`, `Brute Force`, and `Probe` strictly from the trained model's classes, with confidence scores, single-flow simulator, confusion matrix, feature importances, and custom CSV retraining.
- **Threat Level Classification**: Color-coded `HIGH` (Red), `MEDIUM` (Yellow), and `LOW` (Green) risk classification with clear reasoning.
- **Security Alerts**: Prioritized SOC alert feed with mitigation playbooks, threat-level filters, and keyword/IP search.
- **Attack Analytics**: Interactive Plotly visualizations (Normal vs Attack, Attack Type Distribution, Threat Level Distribution, Attack Trends, Network Traffic Analysis, and Protocol Breakdown).
- **Prediction History**: Persistent SQLite storage (`data/cyber_predictions.db`) of every prediction run and record, with filtering and CSV export.
- **Reports**: Downloadable Executive Summary CSV, Detailed Predictions CSV, and Security Alerts CSV.

> **Transparency Note on Data**: The bundled training dataset (`data/network_traffic_dataset.csv`) and sample test CSVs (`data/sample_network_traffic.csv`, `data/sample_mixed_attack_logs.csv`) are realistic synthetic datasets modeled on NSL-KDD / CIC-IDS2017 flow features. All predictions, confidence scores, confusion matrices, and evaluation metrics are computed genuinely by the trained Random Forest model—nothing is hardcoded or faked.

## Project Structure
```text
edi/
├── app.py                     # Streamlit entry point & sidebar navigation
├── train_model.py             # CLI script to generate data & train Random Forest
├── requirements.txt           # Python dependencies
├── .streamlit/config.toml     # Dark-navy Streamlit theme configuration
├── src/
│   ├── config.py              # Schema, paths, threat rules, dark-navy palette
│   ├── dataset_generator.py   # Benchmark training & sample test CSV generator
│   ├── preprocessing.py       # CSV validation & missing-value cleaning
│   ├── ml_model.py            # Leakage-free RF Pipeline, evaluation & inference
│   ├── threat_engine.py       # Threat classification, KPIs & SOC alert generator
│   ├── storage.py             # SQLite prediction history persistence
│   ├── charts.py              # Dark-navy Plotly visualizations
│   ├── reports.py             # Downloadable CSV report builders
│   └── ui_components.py       # Streamlit UI modules A–H
└── tests/
    └── test_pipeline.py       # Automated pytest suite
```

## Installation & Execution

1. **Create and activate a virtual environment** (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Train the Random Forest model** (optional—`app.py` also auto-trains if artifacts are missing):
   ```powershell
   python train_model.py
   ```

4. **Run the Streamlit dashboard**:
   ```powershell
   streamlit run app.py
   ```

5. **Run automated tests**:
   ```powershell
   pytest -v
   ```

## Required CSV Input Columns
Uploaded CSVs must include the 19 network flow feature columns:
`duration`, `src_bytes`, `dst_bytes`, `count`, `srv_count`, `serror_rate`, `rerror_rate`, `same_srv_rate`, `diff_srv_rate`, `dst_host_count`, `dst_host_srv_count`, `dst_host_same_srv_rate`, `dst_host_diff_srv_rate`, `failed_logins`, `logged_in`, `num_compromised`, `protocol_type`, `service`, `flag`.

Optional contextual columns (`timestamp`, `src_ip`, `dst_ip`, `dst_port`) are preserved automatically for alerts, trends, and reporting.
