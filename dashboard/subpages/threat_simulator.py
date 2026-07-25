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

        # Add mock label value to match 29 inputs if needed
        # Isolation forest expects 29 features (one of which is 'label' of user features in CSV)
        # In our features CSV, Isolation forest is trained on 29 features including 'label' (which is the target label in training data)
        # During live inference we can default 'label' to 0 (assume normal initially for scoring).
        if len(X_if[0]) < len(if_features):
            # Fill missing with 0
            temp = np.zeros(len(if_features))
            temp[:len(X_if[0])] = X_if[0]
            X_if = temp.reshape(1, -1)

        # Predict IF Anomaly
        if_score = -if_model.score_samples(X_if)[0]
        # In scikit-learn, score_samples returns negative anomaly scores (closer to 0 is anomaly, closer to -1 is normal)
        # Thus if_score = -score_samples, so a higher score (e.g. > 0.5) indicates higher anomaly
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
            # Map attack type display parameters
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

        # ── 4. Live SHAP Attribution (Live Explanation) ──────────────────────────
        st.markdown("<br/>", unsafe_allow_html=True)
        st.markdown("### 🔬 Live SHAP Feature Attribution")
        st.markdown(
            "The chart below shows which entered values pushed the model toward predicting **"
            f"{pred_attack_label}**. Green bars indicate features pushing toward the class, "
            "red bars represent features pushing against."
        )

        with st.spinner("Calculating SHAP attributions..."):
            # Use small background dataset
            bg_data = features_df[xgb_features].dropna().sample(n=min(30, len(features_df)), random_state=42)
            explainer = shap.TreeExplainer(xgb_model, bg_data.values)
            shap_values = explainer.shap_values(X_xgb, check_additivity=False)
            
            # Extract SHAP attribution vector for the predicted class
            # Multiclass SHAP output format differs by shap version (list of arrays or 3d array)
            if isinstance(shap_values, list):
                class_shap = shap_values[pred_idx][0]
            else:
                # Shape is (samples, features, classes) or (classes, samples, features)
                if len(shap_values.shape) == 3:
                    class_shap = shap_values[0, :, pred_idx]
                else:
                    class_shap = shap_values[0]

            # Match feature names and sort by absolute contribution
            contrib_df = pd.DataFrame({
                "Feature": xgb_features,
                "SHAP Value": class_shap,
                "User Value": [user_data[f] for f in xgb_features]
            })
            contrib_df["Abs SHAP"] = contrib_df["SHAP Value"].abs()
            contrib_df = contrib_df.sort_values("Abs SHAP", ascending=False).head(8)

            # Map display colors
            contrib_df["Color"] = contrib_df["SHAP Value"].apply(
                lambda val: COLORS["accent_green"] if val >= 0 else COLORS["accent_red"]
            )

            # Draw clean horizontal bar chart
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
            
            # Simple text explanation
            top_driver = contrib_df.iloc[0]
            st.info(
                f"💡 **Key Insight**: The main driver for this classification is **`{top_driver['Feature']}`** "
                f"(entered value: `{top_driver['User Value']:.2f}`). A higher values pushes the model directly toward "
                f"flagging the user profile."
            )
