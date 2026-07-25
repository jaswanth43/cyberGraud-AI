"""
CyberGuard AI Dashboard - Shared Utilities

Data loading (cached), color palettes, and common helpers
used across all dashboard pages.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ── Path setup ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data" / "synthetic"
SHAP_PLOTS_DIR = ROOT / "outputs" / "shap_plots"

# ── Color palette ────────────────────────────────────────────────────────────
COLORS = {
    "bg_dark":       "#0a0e1a",
    "bg_card":       "#111827",
    "bg_card2":      "#1a2035",
    "accent_blue":   "#3b82f6",
    "accent_cyan":   "#06b6d4",
    "accent_purple": "#8b5cf6",
    "accent_green":  "#10b981",
    "accent_red":    "#ef4444",
    "accent_orange": "#f59e0b",
    "text_primary":  "#f1f5f9",
    "text_muted":    "#94a3b8",
    "border":        "#1e293b",
}

ATTACK_COLORS = {
    "Brute Force":         "#ef4444",
    "Data Exfiltration":   "#8b5cf6",
    "Device Spoofing":     "#f59e0b",
    "Impossible Travel":   "#f97316",
    "Privilege Escalation": "#06b6d4",
    "Credential Stuffing":  "#1abc9c",
    "Low-and-Slow Exfiltration": "#3498db",
    "Insider Drift":       "#95a5a6",
    "Normal":              "#10b981",
}

DEPT_COLORS = px.colors.qualitative.Bold

# ── Data loaders (all cached) ────────────────────────────────────────────────

@st.cache_data
def load_user_profiles() -> pd.DataFrame:
    path = DATA_DIR / "user_profiles.csv"
    return pd.read_csv(path)


@st.cache_data
def load_events() -> pd.DataFrame:
    path = DATA_DIR / "events_with_attacks.csv"
    df = pd.read_csv(path, parse_dates=["timestamp", "date"])
    return df


@st.cache_data
def load_features() -> pd.DataFrame:
    path = DATA_DIR / "features.csv"
    return pd.read_csv(path)


@st.cache_data
def load_if_predictions() -> pd.DataFrame:
    path = DATA_DIR / "isolation_forest_predictions.csv"
    return pd.read_csv(path)


@st.cache_data
def load_xgb_predictions() -> pd.DataFrame:
    path = DATA_DIR / "xgboost_predictions.csv"
    return pd.read_csv(path)


@st.cache_data
def load_shap_explanations() -> pd.DataFrame | None:
    path = DATA_DIR / "shap_explanations.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


# ── Plotly theme helper ───────────────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=COLORS["text_primary"], family="Inter, sans-serif"),
    margin=dict(l=16, r=16, t=40, b=16),
    legend=dict(
        bgcolor="rgba(17,24,39,0.8)",
        bordercolor=COLORS["border"],
        borderwidth=1,
        font=dict(color=COLORS["text_primary"]),
    ),
    xaxis=dict(
        gridcolor="rgba(30,41,59,0.6)",
        zerolinecolor="rgba(30,41,59,0.6)",
        tickfont=dict(color=COLORS["text_muted"]),
    ),
    yaxis=dict(
        gridcolor="rgba(30,41,59,0.6)",
        zerolinecolor="rgba(30,41,59,0.6)",
        tickfont=dict(color=COLORS["text_muted"]),
    ),
)


def apply_plotly_theme(fig: go.Figure, title: str = "", height: int = 400) -> go.Figure:
    """Apply the CyberGuard dark theme to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(color=COLORS["text_primary"], size=15)),
        height=height,
        **PLOTLY_LAYOUT,
    )
    return fig


# ── KPI card renderer ─────────────────────────────────────────────────────────

def kpi_card(label: str, value: str, delta: str = "", color: str = "#3b82f6", icon: str = "📊") -> str:
    """Return HTML for a styled KPI metric card."""
    delta_html = (
        f'<p style="margin:0;font-size:12px;color:{COLORS["text_muted"]}">{delta}</p>'
        if delta else ""
    )
    return f"""
    <div style="
        background: linear-gradient(135deg, {COLORS['bg_card']} 0%, {COLORS['bg_card2']} 100%);
        border: 1px solid {color}33;
        border-left: 3px solid {color};
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 8px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    ">
        <p style="margin:0;font-size:13px;color:{COLORS['text_muted']};font-weight:500;letter-spacing:.05em;text-transform:uppercase">{icon} {label}</p>
        <p style="margin:4px 0 0 0;font-size:32px;font-weight:700;color:{COLORS['text_primary']};line-height:1">{value}</p>
        {delta_html}
    </div>
    """


# ── Risk badge ────────────────────────────────────────────────────────────────

def risk_badge(score: float) -> str:
    if score >= 80:
        color, label = "#ef4444", "CRITICAL"
    elif score >= 60:
        color, label = "#f97316", "HIGH"
    elif score >= 40:
        color, label = "#f59e0b", "MEDIUM"
    else:
        color, label = "#10b981", "LOW"
    return f'<span style="background:{color}22;color:{color};border:1px solid {color}55;border-radius:4px;padding:2px 8px;font-size:11px;font-weight:600">{label}</span>'


# ── Global CSS injection ───────────────────────────────────────────────────────

GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0e1a 0%, #0f172a 100%) !important;
    border-right: 1px solid #1e293b !important;
}
[data-testid="stSidebar"] * { color: #f1f5f9 !important; }
[data-testid="stSidebar"] .stRadio label { 
    font-size: 14px !important;
    padding: 6px 0 !important;
}

/* Main area */
.main .block-container {
    background: #0a0e1a !important;
    padding-top: 1.5rem !important;
    max-width: 1400px !important;
}
.stApp { background: #0a0e1a !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #111827 !important;
    border-radius: 8px;
    gap: 4px;
    border: 1px solid #1e293b;
}
.stTabs [data-baseweb="tab"] {
    color: #94a3b8 !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    background: #1e40af !important;
    color: #ffffff !important;
    border-radius: 6px !important;
}

/* Dataframe */
.stDataFrame { border-radius: 8px; overflow: hidden; }

/* Selectbox */
.stSelectbox > div > div {
    background: #111827 !important;
    border: 1px solid #1e293b !important;
    color: #f1f5f9 !important;
    border-radius: 8px !important;
}

/* Metric */
[data-testid="metric-container"] {
    background: #111827 !important;
    border: 1px solid #1e293b !important;
    border-radius: 10px !important;
    padding: 12px 16px !important;
}
[data-testid="stMetricValue"] { color: #f1f5f9 !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 12px !important; }

/* Headers */
h1, h2, h3 { color: #f1f5f9 !important; }
p, li { color: #94a3b8; }

/* Gradient Headers */
.hdr-gradient {
    font-size: 28px !important;
    font-weight: 800 !important;
    -webkit-background-clip: text !important;
    background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    color: transparent !important;
    display: inline-block !important;
    margin-bottom: 4px !important;
}
.hdr-executive { background: linear-gradient(90deg, #3b82f6, #8b5cf6) !important; -webkit-background-clip: text !important; }
.hdr-behavior  { background: linear-gradient(90deg, #06b6d4, #3b82f6) !important; -webkit-background-clip: text !important; }
.hdr-attack    { background: linear-gradient(90deg, #ef4444, #f97316) !important; -webkit-background-clip: text !important; }
.hdr-explain   { background: linear-gradient(90deg, #8b5cf6, #06b6d4) !important; -webkit-background-clip: text !important; }
.hdr-investigate { background: linear-gradient(90deg, #10b981, #06b6d4) !important; -webkit-background-clip: text !important; }
.hdr-lstm      { background: linear-gradient(90deg, #8b5cf6, #ef4444) !important; -webkit-background-clip: text !important; }

/* Divider */
hr { border-color: #1e293b !important; }

/* Progress bar */
.stProgress > div > div > div { background: #3b82f6 !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0a0e1a; }
::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #334155; }
</style>
"""


def inject_css():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
