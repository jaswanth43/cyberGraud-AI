"""
CyberGuard AI Dashboard – Page 3: Attack Dashboard

Attack analytics: timeline, type breakdown, top attacked users,
geographic/department distributions.
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    load_events, load_features, load_xgb_predictions,
    COLORS, ATTACK_COLORS, apply_plotly_theme, kpi_card, inject_css,
)


def render():
    inject_css()

    st.markdown(
        '<h1 class="hdr-gradient hdr-attack">🚨 Attack Intelligence Dashboard</h1>'
        '<p style="color:#64748b;font-size:14px;margin-top:0">Threat analysis across the enterprise</p>',
        unsafe_allow_html=True,
    )

    # ── Load data ────────────────────────────────────────────────────────────
    events    = load_events()
    features  = load_features()
    xgb_preds = load_xgb_predictions()

    attacked_features = features[features["label"] == 1].copy()
    attacked_events   = events[events["label"] == 1].copy() if "label" in events.columns else pd.DataFrame()

    # ── KPI row ───────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    total_attacks      = len(attacked_features)
    total_attack_evts  = len(attacked_events)
    attack_types_count = attacked_features["attack_type"].nunique()
    most_common_attack = attacked_features["attack_type"].value_counts().idxmax() if len(attacked_features) else "N/A"

    with k1:
        st.markdown(kpi_card("Attacked Users", str(total_attacks),
                             f"{total_attacks/len(features)*100:.0f}% of workforce",
                             COLORS["accent_red"], "🎯"), unsafe_allow_html=True)
    with k2:
        st.markdown(kpi_card("Attack Events", f"{total_attack_evts:,}",
                             "Malicious events injected",
                             COLORS["accent_orange"], "⚡"), unsafe_allow_html=True)
    with k3:
        st.markdown(kpi_card("Attack Types", str(attack_types_count),
                             "Distinct attack categories",
                             COLORS["accent_purple"], "🔱"), unsafe_allow_html=True)
    with k4:
        st.markdown(kpi_card("Most Common", most_common_attack,
                             "Highest frequency attack",
                             COLORS["accent_cyan"], "📈"), unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#1e293b;margin:8px 0 16px'/>", unsafe_allow_html=True)

    # ── Attack timeline  |  Attack type donut ─────────────────────────────────
    col_tl, col_donut = st.columns([3, 2])

    with col_tl:
        if len(attacked_events) and "date" in attacked_events.columns:
            attacked_events["date"] = pd.to_datetime(attacked_events["date"])

            # Group by date + attack_type
            daily_attack = (
                attacked_events
                .groupby(["date", "attack_type"])
                .size()
                .reset_index(name="count")
            )

            fig_tl = go.Figure()
            for atype in daily_attack["attack_type"].unique():
                sub = daily_attack[daily_attack["attack_type"] == atype]
                color = ATTACK_COLORS.get(atype, "#94a3b8")
                fig_tl.add_trace(go.Scatter(
                    x=sub["date"], y=sub["count"],
                    name=atype,
                    mode="lines+markers",
                    line=dict(color=color, width=2),
                    marker=dict(size=5, color=color),
                    hovertemplate=f"<b>{atype}</b><br>%{{x|%b %d}}: %{{y}} events<extra></extra>",
                ))
            apply_plotly_theme(fig_tl, "🔴 Attack Events Timeline by Type (30 Days)", height=300)
            fig_tl.update_xaxes(showgrid=False)
            st.plotly_chart(fig_tl, use_container_width=True)
        else:
            # Fall back to user-level attack data from features
            if "date" in events.columns:
                events["date"] = pd.to_datetime(events["date"])
            st.info("Attack event timeline data unavailable from events CSV.")

    with col_donut:
        at_counts = attacked_features["attack_type"].value_counts().reset_index()
        at_counts.columns = ["attack_type", "count"]
        colors = [ATTACK_COLORS.get(t, "#94a3b8") for t in at_counts["attack_type"]]

        fig_donut = go.Figure(go.Pie(
            labels=at_counts["attack_type"],
            values=at_counts["count"],
            hole=0.55,
            marker=dict(colors=colors, line=dict(color="#0a0e1a", width=2)),
            textinfo="percent",
            textfont=dict(color=COLORS["text_primary"], size=11),
        ))
        apply_plotly_theme(fig_donut, "Attack Type Distribution", height=300)
        fig_donut.update_layout(showlegend=True, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    # ── Top Attacked Users  |  Department breakdown ───────────────────────────
    col_top, col_dept = st.columns([3, 2])

    with col_top:
        top_attacked = (
            xgb_preds[xgb_preds["true_attack_type"] != "Normal"]
            .sort_values("max_risk_score", ascending=False)
            .head(10)[["user_id", "employee_name", "role", "department",
                        "true_attack_type", "predicted_attack_type",
                        "prediction_confidence", "max_risk_score"]]
            .copy()
        )
        top_attacked["prediction_confidence"] = (top_attacked["prediction_confidence"] * 100).round(1).astype(str) + "%"
        top_attacked["max_risk_score"] = top_attacked["max_risk_score"].round(1)
        top_attacked.columns = ["ID", "Name", "Role", "Dept", "True Attack", "Predicted", "Confidence", "Max Risk"]

        st.markdown(
            '<p style="font-size:14px;font-weight:600;color:#f1f5f9;margin-bottom:6px">'
            '🎯 Top 10 Attacked Users by Risk Score</p>',
            unsafe_allow_html=True,
        )
        st.dataframe(top_attacked, use_container_width=True, height=300, hide_index=True)

    with col_dept:
        dept_attacks = (
            attacked_features
            .groupby("department")
            .agg(
                attacked=("label", "sum"),
                total=("user_id", "count"),
            )
            .reset_index()
        )
        dept_attacks["attack_pct"] = dept_attacks["attacked"] / dept_attacks["total"] * 100
        colors_dept = [ATTACK_COLORS.get(d, "#3b82f6") for d in dept_attacks["department"]]

        fig_dept = go.Figure(go.Bar(
            x=dept_attacks["attacked"],
            y=dept_attacks["department"],
            orientation="h",
            marker=dict(
                color=dept_attacks["attack_pct"],
                colorscale=[[0, "#10b981"], [0.5, "#f59e0b"], [1, "#ef4444"]],
                showscale=True,
                colorbar=dict(title="Attack %", thickness=10, len=0.7,
                              tickfont=dict(color=COLORS["text_muted"])),
            ),
            text=[f"{v:.0f}%" for v in dept_attacks["attack_pct"]],
            textposition="outside",
            textfont=dict(color=COLORS["text_primary"], size=11),
            hovertemplate="<b>%{y}</b><br>Attacked: %{x}<extra></extra>",
        ))
        apply_plotly_theme(fig_dept, "🏢 Department Attack Distribution", height=300)
        fig_dept.update_xaxes(showgrid=False)
        st.plotly_chart(fig_dept, use_container_width=True)

    # ── Office location  |  Role distribution ────────────────────────────────
    col_loc, col_role = st.columns(2)

    with col_loc:
        loc_attacks = (
            attacked_features
            .groupby("office_location")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=True)
        )
        fig_loc = go.Figure(go.Bar(
            x=loc_attacks["count"],
            y=loc_attacks["office_location"],
            orientation="h",
            marker=dict(
                color=loc_attacks["count"],
                colorscale=[[0, "#1e3a5f"], [1, "#3b82f6"]],
                showscale=False,
            ),
            text=loc_attacks["count"],
            textposition="outside",
            textfont=dict(color=COLORS["text_primary"], size=12),
            hovertemplate="<b>%{y}</b><br>Attacks: %{x}<extra></extra>",
        ))
        apply_plotly_theme(fig_loc, "🌍 Attacks by Office Location", height=280)
        fig_loc.update_xaxes(showgrid=False)
        st.plotly_chart(fig_loc, use_container_width=True)

    with col_role:
        role_attacks = (
            attacked_features
            .groupby("role")
            .size()
            .reset_index(name="count")
        )
        role_colors = ["#ef4444", "#f97316", "#8b5cf6", "#3b82f6", "#10b981"]
        fig_role = go.Figure(go.Pie(
            labels=role_attacks["role"],
            values=role_attacks["count"],
            hole=0.45,
            marker=dict(
                colors=role_colors[:len(role_attacks)],
                line=dict(color="#0a0e1a", width=2),
            ),
            textinfo="label+value",
            textfont=dict(color=COLORS["text_primary"], size=12),
        ))
        apply_plotly_theme(fig_role, "👥 Attacked Users by Role", height=280)
        fig_role.update_layout(showlegend=False, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_role, use_container_width=True)

    # ── Attack detail table ───────────────────────────────────────────────────
    st.markdown("<hr style='border-color:#1e293b;margin:12px 0 8px'/>", unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:14px;font-weight:600;color:#f1f5f9;margin-bottom:6px">'
        '📋 Full Attack Register</p>',
        unsafe_allow_html=True,
    )
    at_filter = st.multiselect(
        "Filter by Attack Type",
        options=sorted(attacked_features["attack_type"].unique()),
        default=[],
        key="attack_type_filter",
    )
    display_df = attacked_features.copy()
    if at_filter:
        display_df = display_df[display_df["attack_type"].isin(at_filter)]

    cols = ["user_id", "employee_name", "role", "department",
            "office_location", "attack_type", "max_risk_score",
            "mean_risk_score", "total_events"]
    available = [c for c in cols if c in display_df.columns]
    st.dataframe(display_df[available], use_container_width=True, height=300, hide_index=True)
