"""
CyberGuard AI Dashboard – Page 5: User Investigation

Deep-dive forensics for a selected user: full profile, feature
vector, risk gauge, complete event timeline, ML predictions.
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    load_events, load_features, load_if_predictions, load_xgb_predictions,
    load_shap_explanations, load_user_profiles,
    COLORS, ATTACK_COLORS, apply_plotly_theme, kpi_card, inject_css,
)

# Numeric feature columns (same order as feature_engineering output)
FEATURE_DISPLAY_COLS = [
    "login_count", "logout_count", "http_count", "api_count", "file_count",
    "usb_connect_count", "usb_disconnect_count", "email_send_count",
    "email_receive_count", "failed_login_count", "unique_devices", "unique_ips",
    "unique_resources", "active_days", "avg_events_per_day", "total_events",
    "first_login_hour", "last_logout_hour", "max_risk_score", "mean_risk_score",
    "sum_risk_score", "resource_diversity", "device_diversity", "ip_diversity",
]


def _gauge(value: float, title: str, max_val: float = 100,
           color: str = "#3b82f6", suffix: str = "") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        number=dict(suffix=suffix, font=dict(size=28, color=COLORS["text_primary"])),
        title=dict(text=title, font=dict(size=13, color=COLORS["text_muted"])),
        gauge=dict(
            axis=dict(range=[0, max_val], tickcolor=COLORS["text_muted"]),
            bar=dict(color=color),
            bgcolor="rgba(30,41,59,0.3)",
            borderwidth=0,
            steps=[
                dict(range=[0, max_val * 0.33], color="rgba(16,185,129,0.1)"),
                dict(range=[max_val * 0.33, max_val * 0.66], color="rgba(245,158,11,0.1)"),
                dict(range=[max_val * 0.66, max_val], color="rgba(239,68,68,0.1)"),
            ],
            threshold=dict(line=dict(color=color, width=3), thickness=0.75, value=value),
        ),
    ))
    fig.update_layout(
        height=200, margin=dict(l=20, r=20, t=48, b=8),
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color=COLORS["text_primary"]),
    )
    return fig


def render():
    inject_css()

    st.markdown(
        '<h1 class="hdr-gradient hdr-investigate">🕵️ User Investigation Panel</h1>'
        '<p style="color:#64748b;font-size:14px;margin-top:0">Forensic deep-dive into any user\'s security posture</p>',
        unsafe_allow_html=True,
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    events    = load_events()
    features  = load_features()
    if_preds  = load_if_predictions()
    xgb_preds = load_xgb_predictions()
    shap_df   = load_shap_explanations()
    profiles  = load_user_profiles()

    # ── User selector ─────────────────────────────────────────────────────────
    user_options = sorted(features["user_id"].unique())
    col_sel, col_badge = st.columns([2, 3])

    with col_sel:
        selected_uid = st.selectbox(
            "🔍 Select User to Investigate",
            user_options,
            format_func=lambda uid: (
                f"{'⚠️ ' if features.loc[features['user_id']==uid,'label'].values[0]==1 else '✅ '}"
                f"{uid} – {features.loc[features['user_id']==uid,'employee_name'].values[0]}"
            ),
            key="investigation_user",
        )

    # ── Pull user data ────────────────────────────────────────────────────────
    user_feats  = features[features["user_id"] == selected_uid].iloc[0]
    user_events = events[events["user_id"] == selected_uid].copy().sort_values("timestamp")
    user_if     = if_preds[if_preds["user_id"] == selected_uid]
    user_xgb    = xgb_preds[xgb_preds["user_id"] == selected_uid]
    user_shap   = shap_df[shap_df["user_id"] == selected_uid] if shap_df is not None else None
    user_prof   = profiles[profiles["user_id"] == selected_uid]

    is_attacked      = int(user_feats["label"]) == 1
    attack_type      = str(user_feats["attack_type"]) if is_attacked else "Normal"
    is_anomaly       = bool(user_if["is_anomaly"].values[0]) if len(user_if) else False
    anomaly_score    = float(user_if["anomaly_score"].values[0]) if len(user_if) else 0.0
    pred_attack      = str(user_xgb["predicted_attack_type"].values[0]) if len(user_xgb) else "Normal"
    confidence       = float(user_xgb["prediction_confidence"].values[0]) if len(user_xgb) else 1.0
    max_risk         = float(user_feats["max_risk_score"])
    mean_risk        = float(user_feats["mean_risk_score"])

    status_color = ATTACK_COLORS.get(attack_type, COLORS["accent_green"]) if is_attacked else COLORS["accent_green"]

    with col_badge:
        device_type = user_prof["device_type"].values[0] if len(user_prof) and "device_type" in user_prof else "N/A"
        auth_method = user_prof["authentication_method"].values[0] if len(user_prof) and "authentication_method" in user_prof else "N/A"
        os_name     = user_prof["operating_system"].values[0] if len(user_prof) and "operating_system" in user_prof else "N/A"

        st.markdown(f"""
        <div style="background:linear-gradient(135deg,{COLORS['bg_card']},{COLORS['bg_card2']});
             border:1px solid {status_color}44;border-radius:14px;padding:18px 22px;
             border-left:4px solid {status_color}">
          <div style="display:flex;justify-content:space-between;align-items:flex-start">
            <div>
              <p style="margin:0;font-size:20px;font-weight:700;color:#f1f5f9">
                {user_feats['employee_name']}</p>
              <p style="margin:2px 0 0;font-size:12px;color:#94a3b8">{selected_uid}</p>
            </div>
            <span style="background:{status_color}22;color:{status_color};
                  border:1px solid {status_color}55;border-radius:20px;
                  padding:4px 14px;font-size:12px;font-weight:700">
              {'⚠️ ' + attack_type.upper() if is_attacked else '✅ NORMAL'}
            </span>
          </div>
          <div style="display:flex;gap:20px;margin-top:12px;flex-wrap:wrap">
            <span style="color:#94a3b8;font-size:12px">🎭 <b style="color:#f1f5f9">{user_feats['role']}</b></span>
            <span style="color:#94a3b8;font-size:12px">🏢 <b style="color:#f1f5f9">{user_feats['department']}</b></span>
            <span style="color:#94a3b8;font-size:12px">📍 <b style="color:#f1f5f9">{user_feats['office_location']}</b></span>
            <span style="color:#94a3b8;font-size:12px">💻 <b style="color:#f1f5f9">{device_type}</b></span>
            <span style="color:#94a3b8;font-size:12px">🔐 <b style="color:#f1f5f9">{auth_method}</b></span>
            <span style="color:#94a3b8;font-size:12px">🖥️ <b style="color:#f1f5f9">{os_name}</b></span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#1e293b;margin:12px 0'/>", unsafe_allow_html=True)

    # ── Risk gauges ──────────────────────────────────────────────────────────
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        risk_color = "#ef4444" if max_risk >= 80 else "#f59e0b" if max_risk >= 40 else "#10b981"
        st.plotly_chart(_gauge(max_risk, "Max Risk Score", 100, risk_color), use_container_width=True)
    with g2:
        anom_color = "#ef4444" if is_anomaly else "#10b981"
        st.plotly_chart(_gauge(anomaly_score * 100, "IF Anomaly Score (×100)", 100, anom_color), use_container_width=True)
    with g3:
        conf_color = ATTACK_COLORS.get(pred_attack, "#10b981") if pred_attack != "Normal" else "#10b981"
        st.plotly_chart(_gauge(confidence * 100, "XGB Confidence", 100, conf_color, "%"), use_container_width=True)
    with g4:
        ev_norm = min(int(user_feats["total_events"]) / 700 * 100, 100)
        st.plotly_chart(_gauge(ev_norm, "Activity Level", 100, "#06b6d4", ""), use_container_width=True)

    st.markdown("<hr style='border-color:#1e293b;margin:4px 0 12px'/>", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "📋 Event Timeline",
        "📊 Feature Vector",
        "🔬 SHAP Explanation",
    ])

    # ── Tab 1: Event timeline ─────────────────────────────────────────────────
    with tab1:
        if "timestamp" in user_events.columns and len(user_events):
            user_events["timestamp"] = pd.to_datetime(user_events["timestamp"])

            EVENT_COLORS_MAP = {
                "Logon": "#10b981", "Logoff": "#6b7280", "HTTP": "#3b82f6",
                "File": "#8b5cf6", "API": "#06b6d4", "USB Connect": "#f59e0b",
                "USB Disconnect": "#d97706", "Print": "#64748b",
                "Email Send": "#f97316", "Email Receive": "#ec4899",
            }

            fig_ev = go.Figure()
            for etype, grp in user_events.groupby("event_type"):
                ec = EVENT_COLORS_MAP.get(etype, "#94a3b8")
                hover_cols = []
                for _, r in grp.iterrows():
                    res = r.get("resource", "N/A")
                    rs  = r.get("risk_score", 0)
                    st_ = r.get("status", "N/A")
                    hover_cols.append(f"{etype}<br>Resource: {res}<br>Risk: {rs}<br>Status: {st_}")

                fig_ev.add_trace(go.Scatter(
                    x=grp["timestamp"],
                    y=[etype] * len(grp),
                    mode="markers",
                    name=etype,
                    marker=dict(size=7, color=ec, opacity=0.8),
                    text=hover_cols,
                    hovertemplate="%{text}<br><b>%{x}</b><extra></extra>",
                ))
            apply_plotly_theme(fig_ev, f"Event Timeline – {selected_uid}", height=380)
            fig_ev.update_xaxes(showgrid=True)
            fig_ev.update_yaxes(showgrid=False)
            st.plotly_chart(fig_ev, use_container_width=True)
        else:
            st.info("No event data found for this user.")

        # Raw event table with search
        max_ev = st.slider("Max events to display", 50, 1000, 200, 50, key="inv_ev_slider")
        display_cols = ["timestamp", "event_type", "resource", "application",
                        "source_ip", "status", "risk_score"]
        if "attack_type" in user_events.columns:
            display_cols.append("attack_type")
        available = [c for c in display_cols if c in user_events.columns]
        st.dataframe(user_events[available].head(max_ev), use_container_width=True,
                     height=280, hide_index=True)

    # ── Tab 2: Feature vector ─────────────────────────────────────────────────
    with tab2:
        avail_feats = [f for f in FEATURE_DISPLAY_COLS if f in user_feats.index]
        feat_values = [user_feats[f] for f in avail_feats]

        # Compare vs dataset average
        avg_values = [features[f].mean() for f in avail_feats]
        delta_vals = [v - a for v, a in zip(feat_values, avg_values)]

        feat_df = pd.DataFrame({
            "Feature": avail_feats,
            "User Value": [round(v, 4) for v in feat_values],
            "Dataset Avg": [round(a, 4) for a in avg_values],
            "Δ vs Avg": [round(d, 4) for d in delta_vals],
        })

        # Color bar chart
        fig_feat = go.Figure(go.Bar(
            x=feat_df["User Value"],
            y=feat_df["Feature"],
            orientation="h",
            marker=dict(
                color=delta_vals,
                colorscale=[[0, "#10b981"], [0.5, "#f1f5f9"], [1, "#ef4444"]],
                cmin=min(delta_vals) if delta_vals else -1,
                cmid=0,
                cmax=max(delta_vals) if delta_vals else 1,
                showscale=True,
                colorbar=dict(title="Δ Avg", thickness=10, len=0.7,
                              tickfont=dict(color=COLORS["text_muted"])),
            ),
            hovertemplate="<b>%{y}</b><br>Value: %{x}<extra></extra>",
        ))
        apply_plotly_theme(fig_feat, "Feature Values vs Dataset Average", height=540)
        fig_feat.update_xaxes(showgrid=False)
        st.plotly_chart(fig_feat, use_container_width=True)

        st.dataframe(feat_df, use_container_width=True, height=300, hide_index=True)

    # ── Tab 3: SHAP explanation ────────────────────────────────────────────────
    with tab3:
        if user_shap is not None and len(user_shap):
            row = user_shap.iloc[0]

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"""
                <div style="background:{COLORS['bg_card']};border:1px solid #1e293b;
                     border-radius:10px;padding:16px 20px">
                  <p style="color:#94a3b8;font-size:12px;margin:0">🔍 IF Anomaly Score</p>
                  <p style="color:#f1f5f9;font-size:24px;font-weight:700;margin:4px 0">
                    {row['if_anomaly_score']:.4f}</p>
                  <p style="color:{'#ef4444' if row['if_is_anomaly'] else '#10b981'};font-size:13px;margin:0">
                    {'⚠️ ANOMALY DETECTED' if row['if_is_anomaly'] else '✅ Normal Behavior'}</p>
                </div>
                """, unsafe_allow_html=True)

            with col_b:
                pred_c = ATTACK_COLORS.get(str(row['predicted_attack']), COLORS["accent_green"])
                st.markdown(f"""
                <div style="background:{COLORS['bg_card']};border:1px solid #1e293b;
                     border-radius:10px;padding:16px 20px">
                  <p style="color:#94a3b8;font-size:12px;margin:0">🤖 XGBoost Prediction</p>
                  <p style="color:{pred_c};font-size:24px;font-weight:700;margin:4px 0">
                    {row['predicted_attack']}</p>
                  <p style="color:#94a3b8;font-size:13px;margin:0">
                    Top driver: <b style="color:#f1f5f9">{row['top_shap_feature']}</b>
                    (|SHAP| = {row['top_shap_value']:.4f})</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div style='height:12px'/>", unsafe_allow_html=True)

            # Show anomaly force plot if available
            from utils import SHAP_PLOTS_DIR
            force_plots = list(SHAP_PLOTS_DIR.glob(f"03_anomaly_*{selected_uid}*.png"))
            if force_plots:
                st.markdown(
                    '<p style="font-size:13px;font-weight:600;color:#f1f5f9;margin-bottom:6px">'
                    '🔬 SHAP Force Plot (Anomaly Detection)</p>',
                    unsafe_allow_html=True,
                )
                st.image(str(force_plots[0]), use_container_width=True)
            else:
                st.info(f"No force plot generated for {selected_uid}. "
                        "Force plots are generated for the top 5 highest anomaly-score users.")

        else:
            st.info(
                "SHAP explanations not available. "
                "Run `python models/shap_analysis.py` to generate them."
            )
