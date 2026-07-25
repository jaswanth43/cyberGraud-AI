"""
CyberGuard AI Dashboard – Page 1: Executive Dashboard

High-level SOC overview: KPIs, risk heatmap, attack trend,
top-risk users table.
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    load_events, load_features, load_if_predictions, load_xgb_predictions,
    load_user_profiles, COLORS, ATTACK_COLORS, apply_plotly_theme,
    kpi_card, risk_badge, inject_css,
)


def render():
    inject_css()

    st.markdown(
        '<h1 class="hdr-gradient hdr-executive">⚡ Executive Security Dashboard</h1>'
        '<p style="color:#64748b;font-size:14px;margin-top:0">Real-time SOC overview · July 2026</p>',
        unsafe_allow_html=True,
    )

    # ── Load data ────────────────────────────────────────────────────────────
    events     = load_events()
    features   = load_features()
    if_preds   = load_if_predictions()
    xgb_preds  = load_xgb_predictions()
    profiles   = load_user_profiles()

    total_users    = len(features)
    total_events   = len(events)
    total_attacks  = int(features["label"].sum())
    attack_events  = int((events["label"] == 1).sum()) if "label" in events.columns else 265
    anomalies_det  = int(if_preds["is_anomaly"].sum())
    detection_rate = f"{anomalies_det / total_attacks * 100:.0f}%" if total_attacks else "N/A"
    false_pos      = int(if_preds[(if_preds["is_anomaly"] == 1) & (if_preds["true_label"] == 0)].shape[0])

    # ── KPI Row ──────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(kpi_card("Total Users", f"{total_users:,}", "Monitored enterprise users",
                             COLORS["accent_blue"], "👥"), unsafe_allow_html=True)
    with k2:
        st.markdown(kpi_card("Total Events", f"{total_events:,}", "30-day activity window",
                             COLORS["accent_cyan"], "📋"), unsafe_allow_html=True)
    with k3:
        st.markdown(kpi_card("Attack Events", f"{attack_events:,}",
                             f"{total_attacks} users compromised",
                             COLORS["accent_red"], "🚨"), unsafe_allow_html=True)
    with k4:
        st.markdown(kpi_card("Detection Rate", detection_rate,
                             f"{anomalies_det} detected · {false_pos} false positive",
                             COLORS["accent_green"], "🛡️"), unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#1e293b;margin:8px 0 16px'/>", unsafe_allow_html=True)

    # ── Row 2: Attack Timeline  |  Attack Type Distribution ─────────────────
    col_left, col_right = st.columns([3, 2])

    with col_left:
        # Attack events per day
        if "date" in events.columns and "label" in events.columns:
            daily = (
                events[events["label"] == 1]
                .groupby("date")
                .size()
                .reset_index(name="attacks")
            )
            daily["date"] = pd.to_datetime(daily["date"])
            all_dates = pd.date_range(events["date"].min(), events["date"].max())
            daily = daily.set_index("date").reindex(all_dates, fill_value=0).reset_index()
            daily.columns = ["date", "attacks"]

            fig_trend = go.Figure()
            fig_trend.add_trace(go.Scatter(
                x=daily["date"], y=daily["attacks"],
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(239,68,68,0.12)",
                line=dict(color=COLORS["accent_red"], width=2),
                name="Attack Events",
            ))
            apply_plotly_theme(fig_trend, "🔴 Attack Event Timeline (30 Days)", height=280)
            fig_trend.update_xaxes(showgrid=False)
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.info("Attack timeline data unavailable.")

    with col_right:
        # Attack type donut
        attack_type_counts = (
            features[features["label"] == 1]["attack_type"]
            .value_counts()
            .reset_index()
        )
        attack_type_counts.columns = ["attack_type", "count"]
        colors = [ATTACK_COLORS.get(t, "#94a3b8") for t in attack_type_counts["attack_type"]]

        fig_donut = go.Figure(go.Pie(
            labels=attack_type_counts["attack_type"],
            values=attack_type_counts["count"],
            hole=0.6,
            marker=dict(colors=colors, line=dict(color="#0a0e1a", width=2)),
            textinfo="percent",
            textfont=dict(color=COLORS["text_primary"], size=11),
        ))
        apply_plotly_theme(fig_donut, "Attack Type Distribution", height=280)
        fig_donut.update_layout(showlegend=True, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    # ── Row 3: Department Risk Heatmap  |  Top Risk Users ───────────────────
    col_heat, col_top = st.columns([3, 2])

    with col_heat:
        dept_attack = (
            features.groupby("department")
            .agg(
                total_users=("user_id", "count"),
                attacked_users=("label", "sum"),
                mean_risk=("mean_risk_score", "mean"),
                max_risk=("max_risk_score", "max"),
            )
            .reset_index()
        )
        dept_attack["attack_rate"] = (
            dept_attack["attacked_users"] / dept_attack["total_users"] * 100
        ).round(1)

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=dept_attack["department"],
            y=dept_attack["attack_rate"],
            marker=dict(
                color=dept_attack["max_risk"],
                colorscale=[[0, "#10b981"], [0.5, "#f59e0b"], [1, "#ef4444"]],
                showscale=True,
                colorbar=dict(title="Max Risk", thickness=12, len=0.8,
                              tickfont=dict(color=COLORS["text_muted"])),
            ),
            text=[f"{v:.0f}%" for v in dept_attack["attack_rate"]],
            textposition="outside",
            textfont=dict(color=COLORS["text_primary"], size=11),
            hovertemplate="<b>%{x}</b><br>Attack Rate: %{y:.1f}%<extra></extra>",
        ))
        apply_plotly_theme(fig_bar, "🏢 Department Attack Rate (%)", height=300)
        fig_bar.update_xaxes(showgrid=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_top:
        st.markdown(
            '<p style="font-size:14px;font-weight:600;color:#f1f5f9;margin-bottom:8px">'
            '🎯 Top 10 High-Risk Users</p>',
            unsafe_allow_html=True,
        )
        top_users = (
            if_preds.sort_values("anomaly_score", ascending=False)
            .head(10)[["user_id", "employee_name", "role", "anomaly_score", "attack_type"]]
            .copy()
        )
        top_users["anomaly_score"] = top_users["anomaly_score"].round(3)
        top_users["attack_type"] = top_users["attack_type"].fillna("Normal")
        top_users.columns = ["ID", "Name", "Role", "Risk Score", "Attack Type"]
        st.dataframe(
            top_users,
            use_container_width=True,
            height=280,
            hide_index=True,
        )

    # ── Row 4: Security Posture Gauges ───────────────────────────────────────
    st.markdown("<hr style='border-color:#1e293b;margin:12px 0'/>", unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:15px;font-weight:600;color:#f1f5f9;margin-bottom:12px">'
        '🔒 Security Posture Indicators</p>',
        unsafe_allow_html=True,
    )

    g1, g2, g3, g4 = st.columns(4)

    def gauge(value, title, max_val=100, color="#3b82f6", suffix=""):
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=value,
            number=dict(suffix=suffix, font=dict(size=22, color=COLORS["text_primary"])),
            title=dict(text=title, font=dict(size=12, color=COLORS["text_muted"])),
            gauge=dict(
                axis=dict(range=[0, max_val], tickcolor=COLORS["text_muted"]),
                bar=dict(color=color),
                bgcolor="rgba(30,41,59,0.4)",
                borderwidth=0,
                steps=[dict(range=[0, max_val * 0.5], color="rgba(30,41,59,0.2)"),
                       dict(range=[max_val * 0.5, max_val], color="rgba(30,41,59,0.1)")],
            ),
        ))
        fig.update_layout(height=160, margin=dict(l=16, r=16, t=32, b=8),
                          paper_bgcolor="rgba(0,0,0,0)", font=dict(color=COLORS["text_primary"]))
        return fig

    precision = float(if_preds[if_preds["is_anomaly"] == 1]["true_label"].mean() * 100) if if_preds["is_anomaly"].sum() > 0 else 0
    recall    = float(if_preds[if_preds["true_label"] == 1]["is_anomaly"].mean() * 100) if if_preds["true_label"].sum() > 0 else 0
    attack_pct = total_attacks / total_users * 100
    avg_risk   = float(features["mean_risk_score"].mean())

    with g1:
        st.plotly_chart(gauge(precision, "IF Precision", color="#3b82f6", suffix="%"),
                        use_container_width=True)
    with g2:
        st.plotly_chart(gauge(recall, "IF Recall", color="#8b5cf6", suffix="%"),
                        use_container_width=True)
    with g3:
        st.plotly_chart(gauge(attack_pct, "Users Under Attack", color="#ef4444", suffix="%"),
                        use_container_width=True)
    with g4:
        st.plotly_chart(gauge(min(avg_risk * 10, 100), "Avg Risk Level", color="#f59e0b", suffix=""),
                        use_container_width=True)
