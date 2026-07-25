"""
CyberGuard AI Dashboard – Page 2: User Behavior Timeline

Per-user activity explorer: event timeline, daily volume,
risk trend, raw event table.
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
    load_events, load_features, load_if_predictions, load_xgb_predictions,
    COLORS, ATTACK_COLORS, apply_plotly_theme, kpi_card, inject_css,
)

EVENT_COLORS = {
    "Logon":          "#10b981",
    "Logoff":         "#6b7280",
    "HTTP":           "#3b82f6",
    "File":           "#8b5cf6",
    "API":            "#06b6d4",
    "USB Connect":    "#f59e0b",
    "USB Disconnect": "#d97706",
    "Print":          "#64748b",
    "Email Send":     "#f97316",
    "Email Receive":  "#ec4899",
}


def render():
    inject_css()

    st.markdown(
        '<h1 class="hdr-gradient hdr-behavior">👤 User Behavior Timeline</h1>'
        '<p style="color:#64748b;font-size:14px;margin-top:0">Drill into individual user activity patterns</p>',
        unsafe_allow_html=True,
    )

    # ── Load data ────────────────────────────────────────────────────────────
    events   = load_events()
    features = load_features()
    if_preds = load_if_predictions()
    xgb_preds = load_xgb_predictions()

    # ── User selector ─────────────────────────────────────────────────────────
    user_options = sorted(features["user_id"].unique())
    col_sel, col_info = st.columns([2, 3])

    with col_sel:
        selected_uid = st.selectbox(
            "🔍 Select User",
            user_options,
            format_func=lambda uid: f"{uid} – {features.loc[features['user_id']==uid,'employee_name'].values[0]}",
        )

    user_feats  = features[features["user_id"] == selected_uid].iloc[0]
    user_events = events[events["user_id"] == selected_uid].copy()
    if "date" in user_events.columns:
        user_events["date"] = pd.to_datetime(user_events["date"])
    user_events = user_events.sort_values("timestamp")

    user_xgb = xgb_preds[xgb_preds["user_id"] == selected_uid]
    user_if  = if_preds[if_preds["user_id"] == selected_uid]

    is_attacked     = int(user_feats["label"]) == 1
    attack_type     = user_feats["attack_type"] if is_attacked else "Normal"
    is_anomaly      = bool(user_if["is_anomaly"].values[0]) if len(user_if) else False
    anomaly_score   = float(user_if["anomaly_score"].values[0]) if len(user_if) else 0.0
    pred_attack     = user_xgb["predicted_attack_type"].values[0] if len(user_xgb) else "Normal"
    confidence      = float(user_xgb["prediction_confidence"].values[0]) if len(user_xgb) else 1.0

    # ── Profile card row ─────────────────────────────────────────────────────
    with col_info:
        status_color = COLORS["accent_red"] if is_attacked else COLORS["accent_green"]
        status_label = f"⚠️ COMPROMISED – {attack_type}" if is_attacked else "✅ NORMAL"
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,{COLORS['bg_card']},{COLORS['bg_card2']});
             border:1px solid {status_color}44;border-radius:12px;padding:16px 20px;
             border-left:3px solid {status_color}">
          <span style="color:{status_color};font-weight:700;font-size:13px">{status_label}</span>
          <div style="display:flex;gap:24px;margin-top:8px;flex-wrap:wrap">
            <span style="color:#94a3b8;font-size:13px">🎭 <b style="color:#f1f5f9">{user_feats['role']}</b></span>
            <span style="color:#94a3b8;font-size:13px">🏢 <b style="color:#f1f5f9">{user_feats['department']}</b></span>
            <span style="color:#94a3b8;font-size:13px">📍 <b style="color:#f1f5f9">{user_feats['office_location']}</b></span>
            <span style="color:#94a3b8;font-size:13px">📅 Active <b style="color:#f1f5f9">{int(user_feats['active_days'])} days</b></span>
            <span style="color:#94a3b8;font-size:13px">🔴 Risk Score <b style="color:#f1f5f9">{user_feats['max_risk_score']:.0f}</b></span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:12px'/>", unsafe_allow_html=True)

    # ── KPI row ───────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(kpi_card("Total Events", f"{int(user_feats['total_events']):,}",
                             "30-day window", COLORS["accent_blue"], "📋"), unsafe_allow_html=True)
    with k2:
        st.markdown(kpi_card("Avg/Day", f"{user_feats['avg_events_per_day']:.1f}",
                             "", COLORS["accent_cyan"], "📊"), unsafe_allow_html=True)
    with k3:
        anomaly_col = COLORS["accent_red"] if is_anomaly else COLORS["accent_green"]
        st.markdown(kpi_card("IF Anomaly Score", f"{anomaly_score:.3f}",
                             "Anomaly" if is_anomaly else "Normal", anomaly_col, "🔍"), unsafe_allow_html=True)
    with k4:
        conf_color = COLORS["accent_red"] if pred_attack != "Normal" else COLORS["accent_green"]
        st.markdown(kpi_card("XGB Prediction", pred_attack,
                             f"{confidence*100:.1f}% confidence", conf_color, "🤖"), unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#1e293b;margin:8px 0 12px'/>", unsafe_allow_html=True)

    # ── Daily event count chart ───────────────────────────────────────────────
    if "date" in user_events.columns and len(user_events):
        daily_counts = user_events.groupby("date").size().reset_index(name="count")

        fig_daily = go.Figure()
        fig_daily.add_trace(go.Bar(
            x=daily_counts["date"],
            y=daily_counts["count"],
            marker=dict(
                color=daily_counts["count"],
                colorscale=[[0, "#1e3a5f"], [1, "#3b82f6"]],
                showscale=False,
            ),
            hovertemplate="<b>%{x|%b %d}</b><br>Events: %{y}<extra></extra>",
        ))
        apply_plotly_theme(fig_daily, f"📅 Daily Event Volume – {selected_uid}", height=200)
        fig_daily.update_xaxes(showgrid=False)
        st.plotly_chart(fig_daily, use_container_width=True)

    # ── Event type distribution  |  Risk timeline ────────────────────────────
    col_et, col_rs = st.columns(2)

    with col_et:
        if "event_type" in user_events.columns and len(user_events):
            et_counts = user_events["event_type"].value_counts().reset_index()
            et_counts.columns = ["event_type", "count"]
            colors_list = [EVENT_COLORS.get(t, "#94a3b8") for t in et_counts["event_type"]]

            fig_pie = go.Figure(go.Pie(
                labels=et_counts["event_type"],
                values=et_counts["count"],
                hole=0.55,
                marker=dict(colors=colors_list, line=dict(color="#0a0e1a", width=2)),
                textinfo="percent",
                textfont=dict(color=COLORS["text_primary"], size=11),
            ))
            apply_plotly_theme(fig_pie, "Event Type Distribution", height=280)
            fig_pie.update_layout(showlegend=True, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)

    with col_rs:
        if "risk_score" in user_events.columns and "date" in user_events.columns and len(user_events):
            daily_risk = (
                user_events.groupby("date")["risk_score"]
                .mean()
                .reset_index()
                .rename(columns={"risk_score": "avg_risk"})
            )
            fig_risk = go.Figure()
            fig_risk.add_trace(go.Scatter(
                x=daily_risk["date"],
                y=daily_risk["avg_risk"],
                mode="lines+markers",
                line=dict(color=COLORS["accent_orange"], width=2),
                marker=dict(size=5, color=COLORS["accent_orange"]),
                fill="tozeroy",
                fillcolor="rgba(245,158,11,0.08)",
                hovertemplate="<b>%{x|%b %d}</b><br>Avg Risk: %{y:.2f}<extra></extra>",
            ))
            apply_plotly_theme(fig_risk, "Daily Average Risk Score", height=280)
            st.plotly_chart(fig_risk, use_container_width=True)

    # ── Raw event table ───────────────────────────────────────────────────────
    st.markdown(
        '<p style="font-size:14px;font-weight:600;color:#f1f5f9;margin:8px 0 4px">'
        '📋 Event Log</p>',
        unsafe_allow_html=True,
    )

    # Filter controls
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        et_filter = st.multiselect(
            "Filter by Event Type",
            options=sorted(user_events["event_type"].unique()) if len(user_events) else [],
            default=[],
            key="et_filter",
        )
    with fc2:
        status_filter = st.multiselect(
            "Filter by Status",
            options=sorted(user_events["status"].unique()) if "status" in user_events.columns and len(user_events) else [],
            default=[],
            key="status_filter",
        )
    with fc3:
        max_rows = st.slider("Max rows to display", 50, 500, 100, 50)

    display_events = user_events.copy()
    if et_filter:
        display_events = display_events[display_events["event_type"].isin(et_filter)]
    if status_filter:
        display_events = display_events[display_events["status"].isin(status_filter)]

    cols_to_show = ["timestamp", "event_type", "resource", "application",
                    "source_ip", "status", "risk_score"]
    if "attack_type" in display_events.columns:
        cols_to_show.append("attack_type")

    available_cols = [c for c in cols_to_show if c in display_events.columns]
    st.dataframe(
        display_events[available_cols].head(max_rows),
        use_container_width=True,
        height=320,
        hide_index=True,
    )
    st.caption(f"Showing {min(len(display_events), max_rows)} of {len(display_events)} events")
