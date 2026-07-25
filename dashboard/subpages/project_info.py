"""
CyberGuard AI Dashboard – Page 7: Project Info & Architecture

Interactive documentation page detailing the SOC platform's internals,
schema definitions, attack definitions, and machine learning pipeline.
"""

import streamlit as st
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import COLORS, inject_css


def render():
    inject_css()

    st.markdown(
        '<h1 class="hdr-gradient hdr-investigate">ℹ️ Project Information & Architecture</h1>'
        '<p style="color:#64748b;font-size:14px;margin-top:0">SOC Intelligence Platform internals and documentation</p>',
        unsafe_allow_html=True,
    )

    st.markdown("<hr style='border-color:#1e293b;margin:8px 0 16px'/>", unsafe_allow_html=True)

    # ── Section 1: Overview ──────────────────────────────────────────────────
    st.markdown("### 🛡️ About CyberGuard AI")
    st.markdown(
        "**CyberGuard AI** is an advanced Security Operations Center (SOC) simulation platform. "
        "It generates synthetic enterprise behavioral access logs, injects realistic cyber-attack patterns, "
        "and trains machine learning models to detect and classify anomalies. "
        "It also features a deep-learning **LSTM Autoencoder** to capture sequence anomalies "
        "and a **SHAP explainability layer** to provide transparent, interpretable reasons for alerts."
    )

    st.markdown("<br/>", unsafe_allow_html=True)

    # ── Section 2: Schema & Features (Tabs) ──────────────────────────────────
    tab_schema, tab_attacks, tab_pipeline = st.tabs([
        "📋 Access Log Schema",
        "🚨 Attack Taxonomy",
        "⚙️ Machine Learning Pipeline"
    ])

    with tab_schema:
        st.markdown("#### 🔍 Enterprise Access Log Fields")
        st.markdown(
            "Each logon, logoff, API call, HTTP request, or device connection generates a log. "
            "Our schema contains standard security traces alongside advanced session-aware columns:"
        )
        
        schema_data = [
            {"Field": "user_id", "Type": "String", "Description": "Unique identifier representing the employee/entity."},
            {"Field": "role", "Type": "String", "Description": "Role profile (Employee, Developer, Admin, Service Account, Edge Device)."},
            {"Field": "timestamp", "Type": "DateTime", "Description": "ISO-8601 connection timestamp."},
            {"Field": "source_ip", "Type": "String", "Description": "Office subnet IP, or remote IP for WFH simulation."},
            {"Field": "event_type", "Type": "String", "Description": "Action: Logon, Logoff, HTTP, File, API, USB Connect, Print, Email."},
            {"Field": "resource", "Type": "String", "Description": "The server, repository, folder, or gateway accessed."},
            {"Field": "status", "Type": "String", "Description": "Result of the connection (Success or Failed)."},
            {"Field": "session_duration", "Type": "Integer", "Description": "Computed session length in minutes (Logoff - Logon)."},
            {"Field": "command_sequence", "Type": "String", "Description": "Ordered pipe-delimited traces of resource:app accesses within the session."}
        ]
        st.table(schema_data)

    with tab_attacks:
        st.markdown("#### 👾 Injected Attack Categories")
        st.markdown(
            "To evaluate our detection systems, the platform injects 8 realistic threat profiles "
            "comprising 0.8% of the total event volumes:"
        )

        st.markdown("""
        1. **Brute Force**: 15–20 failed logon attempts within 2 minutes against a single user account.
        2. **Impossible Travel**: Geographical logins from separate offices (e.g. SF then Singapore) within 5 minutes.
        3. **Device Spoofing**: Login event where a known user suddenly connects using an unrecognized OS or MAC address.
        4. **Data Exfiltration (Bulk)**: Fast download of 40–60 confidential files (e.g., source code, payroll DB) within a single 10-minute session.
        5. **Privilege Escalation**: Non-admin account attempting to query AD Consoles, domain controllers, or admin gateways.
        6. **Credential Stuffing**: Attacking many target accounts sequentially from a single external IP address.
        7. **Low-and-Slow Exfiltration**: 2–4 subtle file downloads daily, spread out over 15–20 days, occurring exclusively during off-hours (11 PM - 4 AM).
        8. **Insider Drift (Edge Case)**: Legitimate user slowly expanding their resource access footprint over 3–4 weeks. Used to test false-alarm rates.
        """)

    with tab_pipeline:
        st.markdown("#### ⚙️ ML Pipeline & Detection Model Architecture")
        
        st.markdown("""
        * **1. Anomaly Detection (Isolation Forest)**:
          Unsupervised baseline detector trained on 30-day aggregate user feature vectors (counts, diversity metrics, ratios). Flags users deviating from population habits.
          
        * **2. Sequence Anomaly Detection (LSTM Autoencoder)**:
          Deep learning model that processes sliding windows of 10 consecutive events per user. Trained exclusively on normal sequences. High reconstruction error indicates sequential deviations (ideal for Low-and-Slow threats).
          
        * **3. Supervised Classification (XGBoost)**:
          Multi-class classifier trained on attacked user profiles. It labels the detected anomalies into specific threat categories.
          
        * **4. Explainability (SHAP - SHapley Additive exPlanations)**:
          Calculates game-theoretic feature attribution scores to tell SOC analysts exactly *why* a user was flagged.
          
        * **5. Cold-Start Strategy**:
          Baselines new users on Day 1 by calculating their Z-scores against the population average *for their specific role*.
          
        * **6. Concept Drift Strategy**:
          Allows user profile baselines to adaptively incorporate natural changes (e.g. shift changes), eliminating false alerts.
        """)

    st.markdown("<hr style='border-color:#1e293b;margin:16px 0'/>", unsafe_allow_html=True)

    # ── Section 3: Technical Specs ───────────────────────────────────────────
    st.markdown("### 💻 Technology Stack")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **Core Engines**
        - Python 3.13
        - Pandas 2.2.0
        - NumPy 1.26.2
        """)
    with col2:
        st.markdown("""
        **Machine Learning**
        - Scikit-learn (Isolation Forest)
        - XGBoost (Attack Classification)
        - TensorFlow/Keras (LSTM Autoencoder)
        """)
    with col3:
        st.markdown("""
        **Explainability & UI**
        - SHAP 0.44.1
        - Streamlit 1.28.1
        - Plotly (Visualizations)
        """)
