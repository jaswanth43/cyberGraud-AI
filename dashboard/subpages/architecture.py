"""
CyberGuard AI Dashboard – Page 8: System Architecture & Data Flow

Interactive architecture subpage containing the conceptual layout,
pipeline stages, and data flow tracking of the SOC anomaly detection system.
"""

import streamlit as st
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import COLORS, inject_css


def render():
    inject_css()

    st.markdown(
        '<h1 class="hdr-gradient hdr-explain">🏗️ System Architecture & Data Flow</h1>'
        '<p style="color:#64748b;font-size:14px;margin-top:0">Step-by-step blueprint of the CyberGuard AI detection engine</p>',
        unsafe_allow_html=True,
    )

    st.markdown("<hr style='border-color:#1e293b;margin:8px 0 16px'/>", unsafe_allow_html=True)

    # Visual Infographic Diagram
    img_path = Path("C:/Users/jaswa/.gemini/antigravity-ide/brain/99e93b4e-61cd-49fb-a502-62ea196f2767/cyberguard_architecture_diagram_1784978193478.png")
    if img_path.exists():
        st.image(str(img_path), caption="CyberGuard AI – Production Threat Detection & Interpretation Pipeline", use_container_width=True)
        st.markdown("<br/>", unsafe_allow_html=True)

    # ── Step-by-Step Data Flow ───────────────────────────────────────────────
    st.markdown("### 🔄 Core Data & Model Pipeline")
    st.markdown(
        "Below is the sequential flow of data from ingestion to the security analyst's dashboard. "
        "Each stage executes dedicated Python modules designed for high-throughput scaling."
    )

    st.markdown("<br/>", unsafe_allow_html=True)

    # Clean CSS-based Steps Layout
    st.markdown("""
    <div style="display:flex;flex-direction:column;gap:16px">
      <!-- Step 1 -->
      <div style="background:#111827;border:1px solid #1e293b;border-radius:10px;padding:16px 20px;border-left:4px solid #3b82f6">
        <h4 style="margin:0;color:#f1f5f9;display:flex;align-items:center;gap:8px">
          <span style="background:#3b82f622;color:#3b82f6;border-radius:50%;width:24px;height:24px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700">1</span>
          Data Simulation & Logging Ingestion
        </h4>
        <p style="margin:6px 0 0;font-size:13px;color:#94a3b8">
          The generator layer (<code style="color:#3b82f6">event_generator.py</code>) simulates regular user habits, while 
          the attack engine (<code style="color:#ef4444">attack_generator.py</code>) injects 8 real-world cyber threat traces (e.g. Credential Stuffing, 
          Low-and-Slow Exfiltration, Device Spoofing) at a target rate of 0.8% of events.
        </p>
        <span style="font-size:11px;color:#475569">Output: <code style="color:#64748b">data/synthetic/events_with_attacks.csv</code></span>
      </div>

      <!-- Step 2 -->
      <div style="background:#111827;border:1px solid #1e293b;border-radius:10px;padding:16px 20px;border-left:4px solid #06b6d4">
        <h4 style="margin:0;color:#f1f5f9;display:flex;align-items:center;gap:8px">
          <span style="background:#06b6d422;color:#06b6d4;border-radius:50%;width:24px;height:24px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700">2</span>
          Stateful Feature Engineering (Feature Store)
        </h4>
        <p style="margin:6px 0 0;font-size:13px;color:#94a3b8">
          Raw connection events are aggregated over a 30-day sliding window per user (<code style="color:#06b6d4">feature_engineering.py</code>). 
          This computes 30 distinct aggregate behavioral metrics including failed login ratios, off-hours access ratios, 
          session length averages, and command sequence entropy.
        </p>
        <span style="font-size:11px;color:#475569">Output: <code style="color:#64748b">data/synthetic/features.csv</code></span>
      </div>

      <!-- Step 3 -->
      <div style="background:#111827;border:1px solid #1e293b;border-radius:10px;padding:16px 20px;border-left:4px solid #8b5cf6">
        <h4 style="margin:0;color:#f1f5f9;display:flex;align-items:center;gap:8px">
          <span style="background:#8b5cf622;color:#8b5cf6;border-radius:50%;width:24px;height:24px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700">3</span>
          Dual-Model Anomaly Detection Layer
        </h4>
        <p style="margin:6px 0 0;font-size:13px;color:#94a3b8">
          The features are evaluated in parallel:
          <br/>• <b>Isolation Forest (Aggregate Anomaly)</b>: Flags macro-level user deviations (e.g. massive downloads or off-hours spikes).
          <br/>• <b>LSTM Autoencoder (Sequence Anomaly)</b>: Deep learning model (<code style="color:#8b5cf6">lstm_autoencoder.py</code>) that evaluates rolling windows of 10 consecutive connection logs to detect time-series changes (like slow exfiltrations) that bypass aggregate statistics.
        </p>
      </div>

      <!-- Step 4 -->
      <div style="background:#111827;border:1px solid #1e293b;border-radius:10px;padding:16px 20px;border-left:4px solid #ef4444">
        <h4 style="margin:0;color:#f1f5f9;display:flex;align-items:center;gap:8px">
          <span style="background:#ef444422;color:#ef4444;border-radius:50%;width:24px;height:24px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700">4</span>
          Supervised Threat Classification (XGBoost)
        </h4>
        <p style="margin:6px 0 0;font-size:13px;color:#94a3b8">
          Any user flagged as anomalous is passed to the <b>XGBoost Classifier</b>. Rather than just reporting an alert, the model 
          classifies the specific threat type (e.g., Privilege Escalation or Brute Force) with a calculated classification probability score.
        </p>
      </div>

      <!-- Step 5 -->
      <div style="background:#111827;border:1px solid #1e293b;border-radius:10px;padding:16px 20px;border-left:4px solid #10b981">
        <h4 style="margin:0;color:#f1f5f9;display:flex;align-items:center;gap:8px">
          <span style="background:#10b98122;color:#10b981;border-radius:50%;width:24px;height:24px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700">5</span>
          Interpretability Layer (SHAP Explainability)
        </h4>
        <p style="margin:6px 0 0;font-size:13px;color:#94a3b8">
          Game-theoretic SHAP explainers (<code style="color:#10b981">shap_analysis.py</code>) run to calculate feature attribution scores. 
          This shows which behaviors drove the alert, and outputs waterfall/force plots directly to the analyst interface.
        </p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br/><hr style='border-color:#1e293b;margin:16px 0'/>", unsafe_allow_html=True)

    # ── Component Block Diagram (Visual) ────────────────────────────────────
    st.markdown("### 📦 Key Python Modules & Data Schemas")
    
    col_code, col_data = st.columns(2)
    
    with col_code:
        st.markdown("""
        **🛠️ Executables Directory Layout**
        - **`generator/`**: Raw log generation & attack injection algorithms.
        - **`preprocessing/`**: Feature store engineering & windowing logic.
        - **`models/`**: Unsupervised, deep learning sequence autoencoders, classifiers, SHAP pipelines, and drift engines.
        - **`dashboard/`**: App router & layout subpages.
        """)
    with col_data:
        st.markdown("""
        **💾 Local Data Store Layout**
        - **`data/synthetic/events_with_attacks.csv`**: Ingested log streams.
        - **`data/synthetic/features.csv`**: Compiled behavioral profiles.
        - **`data/synthetic/shap_explanations.csv`**: Localized attribution scores.
        - **`outputs/shap_plots/`**: Local PNG waterfall charts for SOC alerts.
        """)
