"""
CyberGuard AI – Main Streamlit Application

Enterprise Cybersecurity Behavioral Anomaly Detection Platform
SOC Simulation Dashboard

Run with:
    streamlit run dashboard/app.py
"""

import streamlit as st
import sys
from pathlib import Path

# ── Path setup ───────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

# ── Page configuration (must be first Streamlit call) ────────────────────────
st.set_page_config(
    page_title="CyberGuard AI – SOC Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "CyberGuard AI – Enterprise Cybersecurity Behavioral Anomaly Detection Platform",
    },
)

# ── Import pages ──────────────────────────────────────────────────────────────
from subpages import executive_dashboard
from subpages import user_behavior
from subpages import attack_dashboard
from subpages import explainability
from subpages import user_investigation
from subpages import lstm_analysis
from subpages import project_info
from subpages import architecture
from subpages import threat_simulator

# ── Sidebar branding ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:20px 0 16px">
      <div style="font-size:40px;margin-bottom:6px">🛡️</div>
      <p style="font-size:18px;font-weight:800;color:#f1f5f9;margin:0;
         background:linear-gradient(90deg,#3b82f6,#8b5cf6);
         -webkit-background-clip:text;-webkit-text-fill-color:transparent">
        CyberGuard AI</p>
      <p style="font-size:11px;color:#475569;margin:2px 0 0;letter-spacing:.08em;
         text-transform:uppercase">SOC Intelligence Platform</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#1e293b;margin:0 0 16px'/>", unsafe_allow_html=True)

    # Navigation
    PAGES = {
        "⚡ Executive Dashboard":     "executive",
        "👤 User Behavior Timeline":  "behavior",
        "🚨 Attack Intelligence":     "attacks",
        "🔬 AI Explainability":       "explain",
        "🕵️ User Investigation":      "investigate",
        "🧠 LSTM Sequence Analysis":   "lstm",
        "ℹ️ Project Info & Docs":     "info",
        "🏗️ System Architecture":     "architecture",
        "🕹️ Threat Simulator Sandbox": "simulator",
    }

    selected_page = st.radio(
        "Navigation",
        list(PAGES.keys()),
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#1e293b;margin:16px 0 12px'/>", unsafe_allow_html=True)

    # Dataset stats (static, from known values)
    st.markdown("""
    <div style="background:#111827;border:1px solid #1e293b;border-radius:8px;padding:12px 14px">
      <p style="color:#475569;font-size:10px;font-weight:600;letter-spacing:.1em;
         text-transform:uppercase;margin:0 0 8px">Dataset Statistics</p>
      <div style="display:flex;flex-direction:column;gap:4px">
        <div style="display:flex;justify-content:space-between">
          <span style="color:#64748b;font-size:11px">Users</span>
          <span style="color:#f1f5f9;font-size:11px;font-weight:600">100</span>
        </div>
        <div style="display:flex;justify-content:space-between">
          <span style="color:#64748b;font-size:11px">Total Events</span>
          <span style="color:#f1f5f9;font-size:11px;font-weight:600">57,447</span>
        </div>
        <div style="display:flex;justify-content:space-between">
          <span style="color:#64748b;font-size:11px">Attack Events</span>
          <span style="color:#ef4444;font-size:11px;font-weight:600">437</span>
        </div>
        <div style="display:flex;justify-content:space-between">
          <span style="color:#64748b;font-size:11px">Attacked Users</span>
          <span style="color:#ef4444;font-size:11px;font-weight:600">40</span>
        </div>
        <div style="display:flex;justify-content:space-between">
          <span style="color:#64748b;font-size:11px">IF ROC-AUC</span>
          <span style="color:#10b981;font-size:11px;font-weight:600">0.8367</span>
        </div>
        <div style="display:flex;justify-content:space-between">
          <span style="color:#64748b;font-size:11px">LSTM ROC-AUC</span>
          <span style="color:#10b981;font-size:11px;font-weight:600">0.9783</span>
        </div>
        <div style="display:flex;justify-content:space-between">
          <span style="color:#64748b;font-size:11px">XGB Accuracy</span>
          <span style="color:#10b981;font-size:11px;font-weight:600">85%</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#1e293b;margin:12px 0 8px'/>", unsafe_allow_html=True)

    # Attack type legend
    st.markdown("""
    <div style="background:#111827;border:1px solid #1e293b;border-radius:8px;padding:12px 14px">
      <p style="color:#475569;font-size:10px;font-weight:600;letter-spacing:.1em;
         text-transform:uppercase;margin:0 0 8px">Attack Type Legend</p>
      <div style="display:flex;flex-direction:column;gap:5px">
        <div style="display:flex;align-items:center;gap:8px">
          <div style="width:10px;height:10px;border-radius:50%;background:#ef4444;flex-shrink:0"></div>
          <span style="color:#94a3b8;font-size:11px">Brute Force</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px">
          <div style="width:10px;height:10px;border-radius:50%;background:#8b5cf6;flex-shrink:0"></div>
          <span style="color:#94a3b8;font-size:11px">Data Exfiltration</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px">
          <div style="width:10px;height:10px;border-radius:50%;background:#f59e0b;flex-shrink:0"></div>
          <span style="color:#94a3b8;font-size:11px">Device Spoofing</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px">
          <div style="width:10px;height:10px;border-radius:50%;background:#f97316;flex-shrink:0"></div>
          <span style="color:#94a3b8;font-size:11px">Impossible Travel</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px">
          <div style="width:10px;height:10px;border-radius:50%;background:#06b6d4;flex-shrink:0"></div>
          <span style="color:#94a3b8;font-size:11px">Privilege Escalation</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px">
          <div style="width:10px;height:10px;border-radius:50%;background:#1abc9c;flex-shrink:0"></div>
          <span style="color:#94a3b8;font-size:11px">Credential Stuffing</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px">
          <div style="width:10px;height:10px;border-radius:50%;background:#3498db;flex-shrink:0"></div>
          <span style="color:#94a3b8;font-size:11px">Low-and-Slow Exfil</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px">
          <div style="width:10px;height:10px;border-radius:50%;background:#95a5a6;flex-shrink:0"></div>
          <span style="color:#94a3b8;font-size:11px">Insider Drift</span>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<p style="color:#1e293b;font-size:10px;text-align:center;margin-top:24px">'
        'CyberGuard AI v1.0 · July 2026</p>',
        unsafe_allow_html=True,
    )

# ── Route to selected page ────────────────────────────────────────────────────
page_key = PAGES[selected_page]

if page_key == "executive":
    executive_dashboard.render()
elif page_key == "behavior":
    user_behavior.render()
elif page_key == "attacks":
    attack_dashboard.render()
elif page_key == "explain":
    explainability.render()
elif page_key == "investigate":
    user_investigation.render()
elif page_key == "lstm":
    lstm_analysis.render()
elif page_key == "info":
    project_info.render()
elif page_key == "architecture":
    architecture.render()
elif page_key == "simulator":
    threat_simulator.render()
