"""
CyberGuard AI Dashboard – Page 4: Explainability (SHAP)

Displays pre-generated SHAP visualizations and explanations table.
Global feature importance, dependence plots, anomaly force plots.
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    load_features, load_shap_explanations, load_if_predictions,
    COLORS, ATTACK_COLORS, apply_plotly_theme, kpi_card, inject_css,
    SHAP_PLOTS_DIR,
)


def _show_plot(path: Path, caption: str = ""):
    """Display a SHAP PNG if it exists, else a friendly warning."""
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Plot not found: `{path.name}`. Run `python models/shap_analysis.py` first.")


def render():
    inject_css()

    st.markdown(
        '<h1 class="hdr-gradient hdr-explain">🔬 AI Explainability (SHAP)</h1>'
        '<p style="color:#64748b;font-size:14px;margin-top:0">'
        'Understand <em>why</em> the models flagged each user</p>',
        unsafe_allow_html=True,
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    features   = load_features()
    shap_df    = load_shap_explanations()
    if_preds   = load_if_predictions()

    if shap_df is None:
        st.error(
            "**`shap_explanations.csv` not found.**  \n"
            "Please run `python models/shap_analysis.py` from the project root, then refresh."
        )
        return

    # ── SHAP concepts callout ──────────────────────────────────────────────────
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1a1f35,#0f172a);border:1px solid #1e3a5f;
         border-left:3px solid #8b5cf6;border-radius:10px;padding:14px 18px;margin-bottom:16px">
      <p style="color:#c4b5fd;font-size:13px;font-weight:600;margin:0 0 6px">ℹ️ How to read SHAP values</p>
      <ul style="color:#94a3b8;font-size:12px;margin:0;padding-left:16px">
        <li><b style="color:#ef4444">Red</b> bars push prediction toward <b>anomaly / attack</b></li>
        <li><b style="color:#3b82f6">Blue</b> bars push prediction toward <b>normal</b></li>
        <li><b>Feature Importance</b> = mean(|SHAP value|) across all users</li>
        <li>Force plots show how each feature contributes to one specific prediction</li>
      </ul>
    </div>
    """, unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Global Feature Importance",
        "🌊 SHAP Distribution",
        "📈 Dependence Plots",
        "🔎 User SHAP Details",
    ])

    # ── Tab 1: Global feature importance ──────────────────────────────────────
    with tab1:
        col_a, col_b = st.columns([3, 2])
        with col_a:
            _show_plot(
                SHAP_PLOTS_DIR / "01_if_feature_importance.png",
                "Isolation Forest – Global Feature Importance (SHAP bar chart)",
            )
        with col_b:
            # Plotly bar from SHAP explanations data
            top_features = (
                shap_df.groupby("top_shap_feature")["top_shap_value"]
                .mean()
                .sort_values(ascending=True)
                .tail(12)
                .reset_index()
            )
            fig_feats = go.Figure(go.Bar(
                x=top_features["top_shap_value"],
                y=top_features["top_shap_feature"],
                orientation="h",
                marker=dict(
                    color=top_features["top_shap_value"],
                    colorscale=[[0, "#1e3a5f"], [1, "#8b5cf6"]],
                    showscale=False,
                ),
                hovertemplate="<b>%{y}</b><br>Avg |SHAP|: %{x:.4f}<extra></extra>",
            ))
            apply_plotly_theme(fig_feats, "Top Contributing Features (from CSV)", height=380)
            fig_feats.update_xaxes(showgrid=False)
            st.plotly_chart(fig_feats, use_container_width=True)

    # ── Tab 2: SHAP value distribution ────────────────────────────────────────
    with tab2:
        _show_plot(
            SHAP_PLOTS_DIR / "02_if_shap_values.png",
            "Isolation Forest – SHAP Value Distribution (violin/beeswarm)",
        )

    # ── Tab 3: Dependence plots ────────────────────────────────────────────────
    with tab3:
        dep_plots = sorted(SHAP_PLOTS_DIR.glob("05_dependence_*.png"))
        if dep_plots:
            cols = st.columns(min(3, len(dep_plots)))
            for i, p in enumerate(dep_plots):
                with cols[i % len(cols)]:
                    feat_name = "_".join(p.stem.split("_")[3:])
                    _show_plot(p, f"Dependence: {feat_name}")
        else:
            st.info("No dependence plots found. Run the SHAP analysis script.")

        # Also show anomaly force plots
        st.markdown(
            '<p style="font-size:14px;font-weight:600;color:#f1f5f9;margin:16px 0 6px">'
            '🔍 Top 5 Anomaly Force Plots</p>',
            unsafe_allow_html=True,
        )
        force_plots = sorted(SHAP_PLOTS_DIR.glob("03_anomaly_*.png"))
        for p in force_plots:
            uid = p.stem.split("_")[3] if len(p.stem.split("_")) > 3 else ""
            _show_plot(p, f"Force Plot: {uid}")

    # ── Tab 4: User SHAP detail table ─────────────────────────────────────────
    with tab4:
        st.markdown(
            '<p style="font-size:13px;font-weight:600;color:#f1f5f9;margin-bottom:8px">'
            '📋 SHAP Explanation Summary per User</p>',
            unsafe_allow_html=True,
        )

        # Filter controls
        fc1, fc2 = st.columns(2)
        with fc1:
            label_filter = st.selectbox(
                "Filter by True Label",
                ["All"] + sorted(shap_df["true_label"].unique()),
                key="shap_label_filter",
            )
        with fc2:
            anomaly_only = st.checkbox("Show IF anomalies only", value=False, key="shap_anomaly_only")

        display = shap_df.copy()
        if label_filter != "All":
            display = display[display["true_label"] == label_filter]
        if anomaly_only:
            display = display[display["if_is_anomaly"] == 1]

        display["if_anomaly_score"] = display["if_anomaly_score"].round(4)
        display["top_shap_value"] = display["top_shap_value"].round(4)
        st.dataframe(display, use_container_width=True, height=400, hide_index=True)
        st.caption(f"Showing {len(display)} of {len(shap_df)} users")

        # Summary stats row
        st.markdown("<hr style='border-color:#1e293b;margin:12px 0'/>", unsafe_allow_html=True)
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.metric("Total Explained", len(shap_df))
        with s2:
            st.metric("IF Anomalies", int(shap_df["if_is_anomaly"].sum()))
        with s3:
            st.metric("Avg Anomaly Score", f"{shap_df['if_anomaly_score'].mean():.4f}")
        with s4:
            top_f = shap_df["top_shap_feature"].value_counts().idxmax()
            st.metric("Most Common Driver", top_f)
