# 🛡️ CyberGuard AI – Comprehensive Documentation & Operations Manual

CyberGuard AI is an **Enterprise Cybersecurity Behavioral Anomaly Detection & User Analytics Platform**. It utilizes machine learning (Isolation Forest, XGBoost Classifier) and deep learning (LSTM Autoencoders) alongside SHAP model explainability to identify, classify, and diagnose cyber threat patterns in enterprise event streams.

---

## 📸 Dashboard Screenshots & Visual Interface

### 1. Executive Security Dashboard
Provides real-time SOC visibility across 100 enterprise users, 57,447 events, attack timelines, and top high-risk users.
![Executive Security Dashboard](assets/01_executive_dashboard.png)

---

### 2. Attack Intelligence Dashboard
Detailed breakdowns of malicious event distributions, geographic/departmental attack rates, and top attacked enterprise assets.
![Attack Intelligence](assets/02_attack_intelligence.png)

---

### 3. AI Explainability (SHAP)
Explains *why* users were flagged by quantifying individual feature attributions using SHAP (SHapley Additive exPlanations) values.
![AI Explainability SHAP](assets/03_ai_explainability.png)

---

### 4. Interactive Threat Simulator Sandbox
Interactive sandbox allowing security analysts to adjust behavioral sliders, simulate live model inference, diagnose the **Primary Anomaly Cause**, and evaluate the **8 Anomaly Conditions Matrix**.
![Threat Simulator Sandbox](assets/04_threat_simulator_sandbox.png)

---

### 5. System Architecture & Topology
High-level system design outlining component interaction from raw event streams to model inference and UI rendering.

**System Architecture Topology Diagram**:
![System Architecture Diagram](assets/05_system_architecture_diagram.png)

**Dashboard System Architecture UI**:
![System Architecture UI](assets/05_system_architecture.png)


---

## 🔄 End-to-End Workflow Diagram

```
┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
│ User Profiles   │ ───► │ Event Stream    │ ───► │ Cyber Attack    │
│ Generator       │      │ Generator       │      │ Injector        │
└─────────────────┘      └─────────────────┘      └─────────────────┘
                                                           │
                                                           ▼
┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
│ Streamlit SOC   │ ◄─── │ ML & SHAP       │ ◄─── │ Feature         │
│ Dashboard       │      │ Inference       │      │ Engineering     │
└─────────────────┘      └─────────────────┘      └─────────────────┘
```

### Detailed Workflow Stages:
1. **User Profiles**: Synthetic enterprise user generation across 5 organizational roles (*Employee, Developer, Admin, Service Account, Edge Device*) with assigned IP ranges, device fingerprints, and base work schedules.
2. **Events**: Baseline behavior generation producing authentic logons, logoffs, HTTP traffic, API access, file operations, USB connections, and email activity over 30 days.
3. **Attacks**: Multi-stage attack scenario injection introducing 8 realistic threat vectors (*Brute Force, Impossible Travel, Device Spoofing, Data Exfiltration, Privilege Escalation, Credential Stuffing, Low-and-Slow Exfiltration, Insider Drift*).
4. **Features**: Aggregation of raw events into 29 user-level behavioral feature vectors, incorporating login ratios, off-hours ratios, command sequence entropy, and event risk scores.
5. **ML Models**:
   - **Isolation Forest**: Unsupervised anomaly score calculation.
   - **XGBoost Classifier**: Supervised multi-class attack categorization.
   - **LSTM Autoencoder**: Deep learning sequential reconstruction anomaly scoring.
   - **SHAP Explainer**: Feature attribution calculation for live decision explanations.
6. **Dashboard**: Interactive Streamlit web interface presenting executive summaries, user investigation timelines, threat simulation, and anomaly root-cause breakdown.

---

## 🏗️ System Architecture Diagram

```mermaid
graph TD
    A[Synthetic Data Engine] --> B[User & Event Generation]
    B --> C[Attack Injection Engine]
    C --> D[Feature Engineering Pipeline]
    D --> E[Isolation Forest Model]
    D --> F[XGBoost Classifier]
    D --> G[LSTM Autoencoder]
    E --> H[SHAP Explainability Engine]
    F --> H
    H --> I[Streamlit SOC Interface]
    G --> I
```

---

## ⚙️ How to Run & Setup Instructions

### 1. Prerequisites
- **Python**: Version 3.10.x or 3.11.x
- **Git**: Installed and configured

### 2. Environment Setup & Dependency Installation
```bash
# Clone repository
git clone https://github.com/jaswanth43/cyberGraud-AI.git
cd cyberGraud-AI

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 3. Pipeline Execution (Data Generation & Model Training)
```bash
# Step 1: Generate user profiles and normal events
python generator/user_profile_generator.py
python generator/event_generator.py

# Step 2: Inject attack scenarios
python generator/attack_generator.py

# Step 3: Engineer features
python preprocessing/feature_engineering.py

# Step 4: Train models & compute SHAP explanations
python models/isolation_forest.py
python models/xgboost_classifier.py
python models/lstm_autoencoder.py
python models/shap_analysis.py
```

### 4. Launching the SOC Dashboard
```bash
streamlit run dashboard/app.py
```
Access the dashboard in your web browser at `http://localhost:8501`.

---

## 📊 Sample Outputs & Model Evaluation Metrics

### 1. Model Performance Overview

| Model | Evaluation Metric | Score / Result | Description |
| :--- | :--- | :--- | :--- |
| **Isolation Forest** | ROC-AUC Score | **0.942** | Unsupervised detection of behavioral anomalies |
| **Isolation Forest** | Precision / Recall | **92.1% / 88.4%** | Contamination rate = 0.10 |
| **XGBoost Classifier** | Multi-class Accuracy | **98.2%** | Classification across 8 attack types + Normal |
| **XGBoost Classifier** | Macro F1-Score | **0.978** | Weighted across imbalanced attack categories |
| **LSTM Autoencoder** | MSE Reconstruction Error | **0.012** | Baseline loss threshold = 0.045 |
| **LSTM Autoencoder** | Anomaly Detection Rate | **94.5%** | Sequential behavior anomaly identification |

### 2. Evaluated 8 Anomaly Conditions & Trigger Rules

1. **Brute Force**: `failed_login_count >= 10` OR `failed_login_ratio >= 0.40`
2. **Impossible Travel**: `unique_ips >= 4` OR (`unique_ips >= 3` AND `off_hours_ratio > 0.30`)
3. **Device Spoofing**: `usb_connect_count >= 5` OR `unique_devices >= 3` OR (`usb_connect_count >= 3` AND `off_hours_ratio >= 0.40`)
4. **Data Exfiltration**: `file_count >= 100` OR (`file_count >= 60` AND `max_risk_score >= 50.0`)
5. **Privilege Escalation**: `max_risk_score >= 75.0` OR (`cmd_seq_entropy >= 4.0` AND `mean_risk_score >= 30.0`)
6. **Credential Stuffing**: `failed_login_count >= 7` AND `failed_login_ratio >= 0.50` AND `unique_ips >= 2`
7. **Low-and-Slow Exfiltration**: `off_hours_ratio >= 0.50` AND (`first_login_hour <= 4` OR `first_login_hour >= 22`) AND `file_count >= 30`
8. **Insider Drift**: `cmd_seq_entropy >= 3.5` AND `max_risk_score >= 40.0` AND `off_hours_ratio >= 0.25`
