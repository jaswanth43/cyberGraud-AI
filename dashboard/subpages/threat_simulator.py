"""
CyberGuard AI Dashboard – Page 9: Interactive Threat Simulator Sandbox

Allows security analysts to manually input behavioral metrics and run
live model inference with real-time SHAP-based feature attributions.
"""

import streamlit as st
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sys
import xgboost as xgb
import shap

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import COLORS, ATTACK_COLORS, inject_css, apply_plotly_theme


@st.cache_resource
def load_models_and_encoders():
    """Load Isolation Forest, XGBoost Classifier, and encoder from disk."""
    if_model_path = Path("models/isolation_forest.pkl")
    xgb_model_path = Path("models/xgboost_classifier.pkl")
    xgb_encoder_path = Path("models/xgboost_classifier_encoder.pkl")

    with open(if_model_path, "rb") as f:
        if_model = pickle.load(f)

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(xgb_model_path))

    with open(xgb_encoder_path, "rb") as f:
        xgb_encoder = pickle.load(f)

    return if_model, xgb_model, xgb_encoder


def evaluate_8_anomaly_conditions(user_data):
    """
    Evaluates current input parameters against the 8 known CyberGuard AI anomaly/attack conditions.
    Returns diagnostic details for each condition.
    """
    failed_logins = user_data.get("failed_login_count", 0)
    failed_ratio = user_data.get("failed_login_ratio", 0.0)
    off_hours = user_data.get("off_hours_ratio", 0.0)
    first_hour = user_data.get("first_login_hour", 8)
    file_downloads = user_data.get("file_count", 0)
    usb_connects = user_data.get("usb_connect_count", 0)
    unique_ips = user_data.get("unique_ips", 1)
    unique_devices = user_data.get("unique_devices", 1)
    cmd_entropy = user_data.get("cmd_seq_entropy", 0.0)
    mean_risk = user_data.get("mean_risk_score", 0.0)
    max_risk = user_data.get("max_risk_score", 0.0)

    conditions = {
        "Brute Force": {
            "triggered": failed_logins >= 10 or failed_ratio >= 0.40,
            "defining_features": [
                {"name": "failed_login_count", "label": "Failed Logins Count", "val": failed_logins, "threshold": ">= 10", "violated": failed_logins >= 10},
                {"name": "failed_login_ratio", "label": "Failed Login Ratio", "val": f"{failed_ratio:.2f}", "threshold": ">= 0.40", "violated": failed_ratio >= 0.40}
            ],
            "description": "Rapid succession of failed logon attempts indicating automated credential guessing."
        },
        "Impossible Travel": {
            "triggered": unique_ips >= 4 or (unique_ips >= 3 and off_hours > 0.30),
            "defining_features": [
                {"name": "unique_ips", "label": "Unique IP Addresses", "val": unique_ips, "threshold": ">= 4", "violated": unique_ips >= 4},
                {"name": "off_hours_ratio", "label": "Off-Hours Ratio", "val": f"{off_hours:.2f}", "threshold": "> 0.30", "violated": off_hours > 0.30}
            ],
            "description": "Authentications from multiple distinct geographic IP addresses within an impossible timeframe."
        },
        "Device Spoofing": {
            "triggered": usb_connects >= 5 or unique_devices >= 3 or (usb_connects >= 3 and off_hours >= 0.40),
            "defining_features": [
                {"name": "usb_connect_count", "label": "USB Connections", "val": usb_connects, "threshold": ">= 3", "violated": usb_connects >= 3},
                {"name": "off_hours_ratio", "label": "Off-Hours Ratio", "val": f"{off_hours:.2f}", "threshold": ">= 0.40", "violated": off_hours >= 0.40}
            ],
            "description": "Logons or device connections using unapproved hardware, new MAC addresses, or spoofed devices."
        },
        "Data Exfiltration": {
            "triggered": file_downloads >= 100 or (file_downloads >= 60 and max_risk >= 50.0),
            "defining_features": [
                {"name": "file_count", "label": "File Access Count", "val": file_downloads, "threshold": ">= 60", "violated": file_downloads >= 60},
                {"name": "max_risk_score", "label": "Max Risk Score", "val": f"{max_risk:.1f}", "threshold": ">= 50.0", "violated": max_risk >= 50.0}
            ],
            "description": "Abnormal volume of file access and downloads signaling mass data exfiltration."
        },
        "Privilege Escalation": {
            "triggered": max_risk >= 75.0 or (cmd_entropy >= 4.0 and mean_risk >= 30.0),
            "defining_features": [
                {"name": "max_risk_score", "label": "Max Event Risk Score", "val": f"{max_risk:.1f}", "threshold": ">= 75.0", "violated": max_risk >= 75.0},
                {"name": "cmd_seq_entropy", "label": "Command Sequence Entropy", "val": f"{cmd_entropy:.2f}", "threshold": ">= 4.0", "violated": cmd_entropy >= 4.0}
            ],
            "description": "High risk execution or unusual command entropy indicating unauthorized administrative privilege gain."
        },
        "Credential Stuffing": {
            "triggered": failed_logins >= 7 and failed_ratio >= 0.50 and unique_ips >= 2,
            "defining_features": [
                {"name": "failed_login_count", "label": "Failed Logins Count", "val": failed_logins, "threshold": ">= 7", "violated": failed_logins >= 7},
                {"name": "failed_login_ratio", "label": "Failed Login Ratio", "val": f"{failed_ratio:.2f}", "threshold": ">= 0.50", "violated": failed_ratio >= 0.50},
                {"name": "unique_ips", "label": "Unique IPs Used", "val": unique_ips, "threshold": ">= 2", "violated": unique_ips >= 2}
            ],
            "description": "Automated login attempts across multiple IP addresses testing leaked credential lists."
        },
        "Low-and-Slow Exfiltration": {
            "triggered": off_hours >= 0.50 and (first_hour <= 4 or first_hour >= 22) and file_downloads >= 30,
            "defining_features": [
                {"name": "off_hours_ratio", "label": "Off-Hours Ratio", "val": f"{off_hours:.2f}", "threshold": ">= 0.50", "violated": off_hours >= 0.50},
                {"name": "first_login_hour", "label": "First Logon Hour", "val": first_hour, "threshold": "<= 4 or >= 22", "violated": first_hour <= 4 or first_hour >= 22},
                {"name": "file_count", "label": "File Access Count", "val": file_downloads, "threshold": ">= 30", "violated": file_downloads >= 30}
            ],
            "description": "Gradual file access during late night/early morning off-hours aimed at bypassing rate triggers."
        },
        "Insider Drift": {
            "triggered": cmd_entropy >= 3.5 and max_risk >= 40.0 and off_hours >= 0.25,
            "defining_features": [
                {"name": "cmd_seq_entropy", "label": "Command Entropy", "val": f"{cmd_entropy:.2f}", "threshold": ">= 3.5", "violated": cmd_entropy >= 3.5},
                {"name": "max_risk_score", "label": "Max Risk Score", "val": f"{max_risk:.1f}", "threshold": ">= 40.0", "violated": max_risk >= 40.0},
                {"name": "off_hours_ratio", "label": "Off-Hours Ratio", "val": f"{off_hours:.2f}", "threshold": ">= 0.25", "violated": off_hours >= 0.25}
            ],
            "description": "Behavioral deviation over time characterized by high command entropy and abnormal off-hours access."
        }
    }
    return conditions


def render():
    inject_css()

    st.markdown(
        '<h1 class="hdr-gradient hdr-lstm">⚡ Interactive Threat Simulator Sandbox</h1>'
        '<p style="color:#64748b;font-size:14px;margin-top:0">'
        'Tweak user behavioral parameters live and observe anomaly detection & classification outputs'
        '</p>',
        unsafe_allow_html=True,
    )

    st.markdown("<hr style='border-color:#1e293b;margin:8px 0 16px'/>", unsafe_allow_html=True)

    # ── Load resources ────────────────────────────────────────────────────────
    try:
        if_model, xgb_model, xgb_encoder = load_models_and_encoders()
    except Exception as e:
        st.error(f"Error loading models. Make sure you trained them. Error: {e}")
        return

    features_path = Path("data/synthetic/features.csv")
    if not features_path.exists():
        st.error("Features dataset not found. Please run the data generator first.")
        return

    features_df = pd.read_csv(features_path)

    # Determine feature names matching model training schema
    base_exclude = [
        'user_id', 'employee_name', 'role', 'department',
        'office_location', 'attack_type', 'is_attacked'
    ]
    if_features = [col for col in features_df.columns if col not in base_exclude]
    xgb_features = [col for col in features_df.columns if col not in base_exclude + ['label']]

    # ── Sidebar & Template Loader ────────────────────────────────────────────
    st.markdown("### 🎛️ Configure Behavior Profile")
    
    role_options = sorted(features_df["role"].unique())
    col_tpl, col_desc = st.columns([1, 2])
    
    with col_tpl:
        selected_role = st.selectbox("📂 Load Base Template for Role", role_options)

    # Calculate median profile for selected role to pre-populate input fields
    role_median = features_df[features_df["role"] == selected_role].median(numeric_only=True)

    st.markdown("<br/>", unsafe_allow_html=True)

    # Form inputs grouped in columns
    col_log, col_vol, col_risk = st.columns(3)

    with col_log:
        st.markdown("**Authentication Metrics**")
        failed_logins = st.slider("Failed Logins Count", 0, 20, int(role_median.get("failed_login_count", 0)))
        failed_ratio = st.slider("Failed Login Ratio", 0.0, 1.0, float(role_median.get("failed_login_ratio", 0.0)))
        off_hours = st.slider("Off-Hours Logon Ratio", 0.0, 1.0, float(role_median.get("off_hours_ratio", 0.0)))
        first_hour = st.slider("First Logon Hour (0-23)", 0, 23, int(role_median.get("first_login_hour", 8)))

    with col_vol:
        st.markdown("**Resource & Volume Metrics**")
        file_downloads = st.slider("File Access Count", 0, 300, int(role_median.get("file_count", 50)))
        usb_connects = st.slider("USB Connections", 0, 15, int(role_median.get("usb_connect_count", 0)))
        unique_ips = st.slider("Unique IP Addresses Used", 1, 15, int(role_median.get("unique_ips", 1)))
        cmd_entropy = st.slider("Command Sequence Entropy", 0.0, 6.0, float(role_median.get("cmd_seq_entropy", 2.0)))

    with col_risk:
        st.markdown("**Security Risk Traces**")
        mean_risk = st.slider("Mean Event Risk Score", 0.0, 100.0, float(role_median.get("mean_risk_score", 1.0)))
        max_risk = st.slider("Max Event Risk Score", 0.0, 100.0, float(role_median.get("max_risk_score", 5.0)))
        session_dur = st.slider("Avg Session Length (m)", 0, 600, int(role_median.get("avg_session_duration", 120)))

    st.markdown("<br/>", unsafe_allow_html=True)

    # Construct the raw user vector
    user_data = role_median.copy()
    
    # Update with manual form inputs
    user_data["failed_login_count"] = failed_logins
    user_data["failed_login_ratio"] = failed_ratio
    user_data["off_hours_ratio"] = off_hours
    user_data["first_login_hour"] = first_hour
    user_data["file_count"] = file_downloads
    user_data["usb_connect_count"] = usb_connects
    user_data["unique_ips"] = unique_ips
    user_data["cmd_seq_entropy"] = cmd_entropy
    user_data["mean_risk_score"] = mean_risk
    user_data["max_risk_score"] = max_risk
    user_data["avg_session_duration"] = session_dur

    # Trigger action button
    if st.button("🚀 Run Live Threat Detection & Explain", use_container_width=True):
        st.markdown("<hr style='border-color:#1e293b;margin:16px 0'/>", unsafe_allow_html=True)

        # ── 1. Anomaly Detection (IF) ─────────────────────────────────────────
        X_if = user_data[if_features].values.reshape(1, -1)
        X_if = np.nan_to_num(X_if, nan=0.0)

        if len(X_if[0]) < len(if_features):
            temp = np.zeros(len(if_features))
            temp[:len(X_if[0])] = X_if[0]
            X_if = temp.reshape(1, -1)

        # Predict IF Anomaly
        if_score = -if_model.score_samples(X_if)[0]
        is_anomaly = if_model.predict(X_if)[0] == -1

        # ── 2. Threat Classification (XGBoost) ────────────────────────────────
        X_xgb = user_data[xgb_features].values.reshape(1, -1)
        X_xgb = np.nan_to_num(X_xgb, nan=0.0)

        # Predict classification probabilities
        probs = xgb_model.predict_proba(X_xgb)[0]
        pred_idx = np.argmax(probs)
        confidence = probs[pred_idx]
        pred_attack_label = xgb_encoder.inverse_transform([pred_idx])[0]

        # ── 3. Render Results Card ────────────────────────────────────────────
        st.markdown("### 📊 Model Inference Results")
        
        c_status, c_xgb = st.columns(2)
        
        with c_status:
            status_text = "🚨 ANOMALY DETECTED" if is_anomaly else "✅ BEHAVIOR NORMAL"
            status_color = COLORS["accent_red"] if is_anomaly else COLORS["accent_green"]
            st.markdown(f"""
            <div style="background:{status_color}18;border:1px solid {status_color}44;
                 border-radius:10px;padding:20px;text-align:center">
              <h2 style="margin:0;color:{status_color};font-size:26px">{status_text}</h2>
              <p style="margin:6px 0 0;color:#94a3b8;font-size:13px">
                Isolation Forest Score: <b>{if_score:.4f}</b>
              </p>
            </div>
            """, unsafe_allow_html=True)

        with c_xgb:
            attack_display = pred_attack_label
            attack_color = ATTACK_COLORS.get(pred_attack_label, COLORS["accent_blue"])
            if pred_attack_label == "Normal":
                attack_color = COLORS["accent_green"]

            st.markdown(f"""
            <div style="background:{attack_color}18;border:1px solid {attack_color}44;
                 border-radius:10px;padding:20px;text-align:center">
              <h2 style="margin:0;color:{attack_color};font-size:26px">{attack_display.upper()}</h2>
              <p style="margin:6px 0 0;color:#94a3b8;font-size:13px">
                Classifier Confidence: <b>{confidence * 100:.1f}%</b>
              </p>
            </div>
            """, unsafe_allow_html=True)

        # ── 3.5 Anomaly Cause & Defining Features Diagnostic ────────────────
        st.markdown("<br/>", unsafe_allow_html=True)
        st.markdown("### 🎯 Anomaly Cause & Defining Feature Breakdown")

        conditions_eval = evaluate_8_anomaly_conditions(user_data)
        triggered_attacks = [name for name, c in conditions_eval.items() if c["triggered"]]

        if is_anomaly or pred_attack_label != "Normal":
            cause_title = pred_attack_label if pred_attack_label != "Normal" else (triggered_attacks[0] if triggered_attacks else "Unclassified Anomaly")
            
            st.markdown(f"""
            <div style="background:#ef444415;border:1px solid #ef444455;border-left:5px solid #ef4444;border-radius:10px;padding:16px;margin-bottom:16px">
                <h3 style="margin:0 0 6px 0;color:#f87171;font-size:20px">🚨 Primary Anomaly Cause: {cause_title}</h3>
                <p style="margin:0;color:#cbd5e1;font-size:14px">
                    The model flagged this profile as anomalous primarily due to behavioral violations matching the <b>{cause_title}</b> threat pattern.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("#### 📌 Key Features Defining This Anomaly")
            
            violated_features = []
            for cond_name, cond_data in conditions_eval.items():
                if cond_name == cause_title or cond_data["triggered"]:
                    for feat in cond_data["defining_features"]:
                        violated_features.append({
                            "Threat Pattern": cond_name,
                            "Feature Name": feat["label"],
                            "Current Input Value": feat["val"],
                            "Anomaly Trigger Rule": feat["threshold"],
                            "Rule Status": "🚨 VIOLATED" if feat["violated"] else "⚠️ Elevated",
                            "Role Baseline (Median)": f"{role_median.get(feat['name'], 'N/A')}"
                        })
            
            if violated_features:
                feat_df = pd.DataFrame(violated_features).drop_duplicates(subset=["Threat Pattern", "Feature Name"])
                st.dataframe(
                    feat_df,
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Features exhibit anomalous statistical divergence from baseline role parameters.")
        else:
            st.markdown("""
            <div style="background:#10b98115;border:1px solid #10b98155;border-left:5px solid #10b981;border-radius:10px;padding:16px;margin-bottom:16px">
                <h3 style="margin:0 0 6px 0;color:#34d399;font-size:18px">🛡️ No Anomaly Cause Triggered</h3>
                <p style="margin:0;color:#cbd5e1;font-size:14px">
                    All behavioral metrics are within normal baseline thresholds for the selected role profile.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # ── 3.6 8 Anomaly Conditions Evaluation Matrix ───────────────────────
        with st.expander("📋 View Diagnostic Evaluation of All 8 Anomaly Conditions", expanded=True):
            st.markdown("This matrix evaluates current input metrics against all **8 known CyberGuard AI anomaly threat conditions**:")
            
            cols_c1, cols_c2 = st.columns(2)
            cond_keys = list(conditions_eval.keys())
            
            for idx, key in enumerate(cond_keys):
                c_info = conditions_eval[key]
                target_col = cols_c1 if idx % 2 == 0 else cols_c2
                
                status_icon = "🚨" if c_info["triggered"] else "🛡️"
                status_badge = f"<span style='color:{'#f87171' if c_info['triggered'] else '#34d399'};font-weight:bold;'>{status_icon} {'TRIGGERED' if c_info['triggered'] else 'NORMAL'}</span>"
                border_clr = "#ef444455" if c_info["triggered"] else "#1e293b"
                bg_clr = "#ef44440a" if c_info["triggered"] else "#0f172a"
                
                with target_col:
                    st.markdown(f"""
                    <div style="background:{bg_clr};border:1px solid {border_clr};border-radius:8px;padding:12px;margin-bottom:12px">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
                            <b style="color:#f1f5f9;font-size:15px">{idx+1}. {key}</b>
                            {status_badge}
                        </div>
                        <p style="color:#94a3b8;font-size:12px;margin:0 0 8px 0">{c_info['description']}</p>
                        <div style="font-size:12px;color:#cbd5e1;background:#1e293b55;padding:6px 10px;border-radius:6px">
                            <b>Defining Features:</b><br/>
                            {" • ".join([f"{f['label']}: <b>{f['val']}</b> ({f['threshold']})" for f in c_info['defining_features']])}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        # ── 4. Live SHAP Attribution (Live Explanation) ──────────────────────────
        st.markdown("<br/>", unsafe_allow_html=True)
        st.markdown("### 🔬 Live SHAP Feature Attribution")
        st.markdown(
            "The chart below shows which entered values pushed the model toward predicting **"
            f"{pred_attack_label}**. Green bars indicate features pushing toward the class, "
            "red bars represent features pushing against."
        )

        with st.spinner("Calculating SHAP attributions..."):
            bg_data = features_df[xgb_features].dropna().sample(n=min(30, len(features_df)), random_state=42)
            explainer = shap.TreeExplainer(xgb_model, bg_data.values)
            shap_values = explainer.shap_values(X_xgb, check_additivity=False)
            
            if isinstance(shap_values, list):
                class_shap = shap_values[pred_idx][0]
            else:
                if len(shap_values.shape) == 3:
                    class_shap = shap_values[0, :, pred_idx]
                else:
                    class_shap = shap_values[0]

            contrib_df = pd.DataFrame({
                "Feature": xgb_features,
                "SHAP Value": class_shap,
                "User Value": [user_data[f] for f in xgb_features]
            })
            contrib_df["Abs SHAP"] = contrib_df["SHAP Value"].abs()
            contrib_df = contrib_df.sort_values("Abs SHAP", ascending=False).head(8)

            contrib_df["Color"] = contrib_df["SHAP Value"].apply(
                lambda val: COLORS["accent_green"] if val >= 0 else COLORS["accent_red"]
            )

            fig_shap = go.Figure()
            fig_shap.add_trace(go.Bar(
                y=contrib_df["Feature"],
                x=contrib_df["SHAP Value"],
                orientation="h",
                marker=dict(color=contrib_df["Color"]),
                hovertemplate="<b>%{y}</b><br>SHAP Value: %{x:.4f}<extra></extra>"
            ))
            apply_plotly_theme(fig_shap, "Top 8 Behavioral Drivers of Live Decision", height=280)
            fig_shap.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_shap, use_container_width=True)
            
            top_driver = contrib_df.iloc[0]
            st.info(
                f"💡 **Key Insight**: The main driver for this classification is **`{top_driver['Feature']}`** "
                f"(entered value: `{top_driver['User Value']:.2f}`). A higher value pushes the model directly toward "
                f"flagging the user profile as **{pred_attack_label}**."
            )

