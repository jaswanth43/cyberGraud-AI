# CyberGuard AI – Enterprise Behavioral Anomaly Detection Platform
## Comprehensive Project Report & Security Operations Center (SOC) Simulation Analysis

---

## 1. Executive Summary

**CyberGuard AI** is a production-grade Security Operations Center (SOC) simulation system designed to model legitimate user behavior, detect anomalous interactions, and classify specific cyber attacks within an enterprise environment. 

By utilizing unsupervised machine learning (Isolation Forest) alongside deep learning sequence reconstruction (LSTM Autoencoder), the platform flags active compromises and uses supervised models (XGBoost) to classify the specific type of threat. Crucially, the platform features a model-agnostic explainability layer (SHAP) that maps feature attributions, giving SOC analysts clear, human-interpretable reasons why a specific event was flagged.

---

## 2. Platform Architecture

```
                                      +-----------------------------------+
                                      |     generator/ constants.py       |
                                      +-----------------------------------+
                                                        |
                                                        v
                                      +-----------------------------------+
                                      |   generator/ event_generator.py   | ==> [events.csv]
                                      +-----------------------------------+
                                                        |
                                                        v
                                      +-----------------------------------+
                                      |   generator/ attack_generator.py  | ==> [events_with_attacks.csv]
                                      +-----------------------------------+
                                                        |
                                                        v
                                      +-----------------------------------+
                                      | preprocessing/feature_engineer.py | ==> [features.csv]
                                      +-----------------------------------+
                                                        |
                                       +----------------+----------------+
                                       |                                 |
                                       v                                 v
                       +-------------------------------+ +-------------------------------+
                       |  models/ isolation_forest.py  | |  models/ lstm_autoencoder.py  |
                       |      (Aggregate Baseline)     | |      (Sequence-Aware)         |
                       +-------------------------------+ +-------------------------------+
                                       |                                 |
                                       v                                 v
                       [isolation_forest_predictions]            [lstm_predictions]
                                       |
                                       +----------------+
                                                        |
                                                        v
                                      +-----------------------------------+
                                      |   models/ xgboost_classifier.py   | ==> [xgboost_predictions.csv]
                                      +-----------------------------------+
                                                        |
                                                        v
                                      +-----------------------------------+
                                      |     models/ shap_analysis.py      | ==> [shap_explanations.csv]
                                      +-----------------------------------+
                                                        |
                                                        v
                                      +-----------------------------------+
                                      |    dashboard/app.py (Streamlit)   |
                                      +-----------------------------------+
```

---

## 3. Data Schema & Behavioral Assumptions

### 3.1 Event Log Schema
The event log generated matches and extends the required schema with custom behavioral tracking fields:

| Field Name | Data Type | Description |
|---|---|---|
| `user_id` | String | Unique identifier representing the employee (entity) |
| `role` | String | Role: Employee, Developer, Admin, Service Account, Edge Device |
| `timestamp` | DateTime | ISO-8601 Connection/Access timestamp |
| `source_ip` | String | Origin IP (Office subnets or random home ranges for WFH) |
| `office_location`| String | Enterprise location (NYC, SF, London, Tokyo, Singapore) |
| `event_type` | String | logon, logoff, HTTP, File, API, USB Connect, Print, Email |
| `resource` | String | Targeted resource (Git, Jenkins, database, portal, printer) |
| `application` | String | Client application used (Outlook, VS Code, PowerShell, Terminal) |
| `status` | String | Connection result: `Success` or `Failed` |
| `risk_score` | Float | Base risk weight of the action |
| `session_duration`| Integer | Session length in minutes (computed between Logon and Logoff) |
| `command_sequence`| String | Pipe-delimited chronological trace of resource-app actions per session |

### 3.2 Role-Based Behavioral Assumptions
Normal behavior profiles are simulated with strict habits based on enterprise roles:
1. **Employees (70%)**: Interactive hours (8am–5pm), email usage, CRM/HR portals, standard laptops.
2. **Developers (15%)**: High Git/Jenkins activity, Docker commands, terminal execution, workstations.
3. **Admins (5%)**: Access to Active Directory and servers, PowerShell execution, non-standard hours.
4. **Service Accounts (5%)**: Continuous automated API/DB calls, no interactive Logons, container OS.
5. **Edge Devices (5%)**: Highly repetitive Sensor/IoT telemetry gateway transfers, static MAC addresses.

---

## 4. Attack Injection Taxonomy
To simulate realistic threats, 8 distinct attack patterns are injected into benign streams (0.8% of total events):

1. **Brute Force**: 15–20 rapid failed logon attempts within 2 minutes against a single user account.
2. **Impossible Travel**: Logging in from geographically distant cities (e.g., Singapore then London) within a 5-minute window.
3. **Device Spoofing**: Login event where a known `user_id` appears on a device with a mismatched OS, MAC address, and fingerprint.
4. **Data Exfiltration (Bulk)**: Download of 40–60 confidential files (e.g., `financial_records.zip`) within a single 10-minute session.
5. **Privilege Escalation**: Non-admin account accessing restricted administrative API domains (e.g., AD Console, Domain Controllers).
6. **Credential Stuffing**: Multiple user accounts targeted sequentially from a single, static external attacker IP within 10 minutes with high failure rates.
7. **Low-and-Slow Exfiltration**: Small file downloads (2–4 daily) spread out over 15–20 days, happening exclusively during off-hours (11pm–4am) to evade threshold alerts.
8. **Insider Drift (Edge Case)**: Legitimate user slowly expanding their resource access footprint over 3–4 weeks (used to tune false-positive baselines).

---

## 5. Machine Learning Models

### 5.1 Anomaly Detection: Isolation Forest
- **Objective**: Detect overall behavioral anomalies on 30-day aggregate user feature vectors.
- **Features Used (30)**: Event counts, failed login ratios, device diversity, IP diversity, WFH ratios, session lengths, command sequence entropy.
- **Performance**: Achieved **ROC-AUC of 0.8367**. It successfully isolates anomalous profiles but occasionally struggles with slow-moving patterns.

### 5.2 Sequence Anomaly Detection: LSTM Autoencoder (Sequence-Aware)
- **Objective**: Model the temporal structure of connection events to detect sequence anomalies.
- **Mechanism**: Events are encoded as 13-dimensional vectors. A sliding window of $N=10$ sequential events is fed into the LSTM. The model is trained *only* on normal sequences. High reconstruction error indicates sequence anomaly.
- **Performance**: Achieved **ROC-AUC of 0.9783**. The sequence-aware approach successfully identified all compromised users (100% recall), including the complex low-and-slow exfiltrations and credential stuffing.

### 5.3 Classification: XGBoost Classifier
- **Objective**: Classify the anomaly type to guide analyst response.
- **Model**: Multi-class booster trained on labeled anomalies.
- **Performance**: Achieved **85.0% classification accuracy** across all 12 classes (individual and combined overlapping attacks).

---

## 6. Cold-Start and Concept Drift Strategies

### 6.1 Cold-Start Handler
- **Strategy**: Role-based population baselines.
- **Mechanism**: When a new user (with no history) logs in, the platform aggregates their first day of activity. It calculates Z-scores against the population average *for their specific role* (e.g. Developer).
- **Result**: Successfully scores new users. Normal first-day activities get low scores (~14.5), while anomalous day-1 activities (e.g. brute force attempts) scale up to **100.0 risk** and are flagged instantly.

### 6.2 Concept Drift Adaptive Tuning
- **Drift Simulation**: User transitions from day-shift to night-shift/WFH.
- **Evaluation**: 
  - *Phase 1 (Normal)*: Low anomaly score (0.383).
  - *Phase 2 (Drifting)*: Anomaly score spikes to **0.523** (100% flagged as False Positives) under a static profile.
  - *Phase 3 (Adapted)*: Once the new schedule is incorporated into the baseline profile, the score falls back to normal (**0.366**, 0% flagged).

---

## 7. Real-Time Streaming Feasibility
To scale this platform to support real-time enterprise event streams:

1. **Ingestion (Apache Kafka)**: Access logs are published to a Kafka topic (`security-events`).
2. **Streaming Processor (Apache Spark / Flink)**: 
   - A structured streaming application ingests events, maintains stateful windows of 10 events per user, and feeds them to the serialized LSTM Autoencoder for real-time scoring.
   - Micro-batches aggregate daily features and update profile baseline statistics.
3. **Alert Queue (NoSQL / Elasticsearch)**: Anomalous sequences are written to Elasticsearch for real-time dashboard updates.

---

## 8. Known Limitations
- **Sequence Length**: Fixed LSTM window size of 10 events. If a slow attack is spread out over 1000 events, it might get diluted.
- **Class Imbalance**: Synthetic attacks are cleanly defined. In production, real-world attack boundaries are highly overlapping and noisier.
