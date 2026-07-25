"""
Module 7: SHAP Explainability Analysis

Generates SHAP (SHapley Additive exPlanations) explanations for model predictions.
Provides interpretable insights into why users were flagged as anomalies or attacked.

Creates:
- Global feature importance plots
- Force plots for individual predictions
- Dependence plots for top features
- SHAP summary plots
- Local explanations for specific users

Output:
- data/synthetic/shap_explanations.csv
- Visualizations saved to outputs/shap_plots/
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from generator.constants import (
    RANDOM_SEED,
    FEATURES_FILE,
)


class SHAPExplainer:
    """
    SHAP Explainability Analysis.
    
    Generates interpretable explanations for anomaly detection and attack classification.
    Uses SHAP values to show how features contribute to individual predictions.
    """
    
    def __init__(self):
        """Initialize the explainer."""
        self.features_file = FEATURES_FILE
        self.if_model_file = "models/isolation_forest.pkl"
        self.xgb_model_file = "models/xgboost_classifier.pkl"
        self.xgb_encoder_file = "models/xgboost_classifier_encoder.pkl"
        
        self.features_df = None
        self.if_model = None
        self.xgb_model = None
        self.xgb_encoder = None
        
        self.if_explainer = None
        self.xgb_explainer = None
        self.if_shap_values = None
        self.xgb_shap_values = None
        
        self.feature_cols = None
        self.X = None
        
        self.output_dir = Path("outputs")
        self.plots_dir = self.output_dir / "shap_plots"
        self.explanations_file = "data/synthetic/shap_explanations.csv"
        
    def load_data_and_models(self) -> None:
        """Load features and trained models."""
        print("Loading features...")
        self.features_df = pd.read_csv(self.features_file)
        print(f"[OK] Loaded {len(self.features_df)} feature vectors")
        
        # Isolation Forest was trained WITH 'label' (25 features)
        # XGBoost was trained WITHOUT 'label' (24 features)
        # Build both feature sets here.

        base_exclude = [
            'user_id', 'employee_name', 'role', 'department',
            'office_location', 'attack_type', 'is_attacked',
        ]

        # Feature set for IF (includes 'label' — 25 cols)
        self.if_feature_cols = [
            col for col in self.features_df.columns
            if col not in base_exclude
        ]
        # Feature set for XGBoost (excludes 'label' — 24 cols)
        self.feature_cols = [
            col for col in self.features_df.columns
            if col not in base_exclude + ['label']
        ]

        # Primary X uses IF feature set (used for global SHAP)
        self.X = self.features_df[self.if_feature_cols].values
        self.X = np.nan_to_num(self.X, nan=0, posinf=0, neginf=0)

        # XGBoost X (24 features)
        self.X_xgb = self.features_df[self.feature_cols].values
        self.X_xgb = np.nan_to_num(self.X_xgb, nan=0, posinf=0, neginf=0)

        print(f"[OK] Prepared {len(self.if_feature_cols)} features for IF, "
              f"{len(self.feature_cols)} for XGBoost")
        
        # Load Isolation Forest model
        print("\nLoading Isolation Forest model...")
        with open(self.if_model_file, 'rb') as f:
            self.if_model = pickle.load(f)
        print("[OK] Isolation Forest model loaded")
        
        # Load XGBoost model (saved via xgb native save_model, JSON format)
        print("Loading XGBoost model...")
        import xgboost as xgb
        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(self.xgb_model_file)
        print("[OK] XGBoost model loaded")
        
        # Load label encoder
        with open(self.xgb_encoder_file, 'rb') as f:
            self.xgb_encoder = pickle.load(f)
        print("[OK] Label encoder loaded")
    
    def create_explainers(self) -> None:
        """Create SHAP explainers for both models."""
        print("\nCreating SHAP explainers...")
        
        # IF background uses 25-feature X; XGBoost background uses 24-feature X_xgb
        bg_idx = np.random.choice(len(self.X), size=min(50, len(self.X)), replace=False)

        # Create TreeExplainer for Isolation Forest (25 features)
        print("  Creating TreeExplainer for Isolation Forest...")
        self.if_explainer = shap.TreeExplainer(self.if_model, self.X[bg_idx])
        
        # Create TreeExplainer for XGBoost (24 features)
        print("  Creating TreeExplainer for XGBoost...")
        self.xgb_explainer = shap.TreeExplainer(self.xgb_model, self.X_xgb[bg_idx])
        
        print("[OK] SHAP explainers created")
    
    def compute_shap_values(self) -> None:
        """Compute SHAP values for all predictions."""
        print("\nComputing SHAP values...")
        
        # Isolation Forest SHAP values (25 features)
        print("  Computing Isolation Forest SHAP values...")
        self.if_shap_values = self.if_explainer.shap_values(self.X, check_additivity=False)
        print(f"    [OK] Shape: {self.if_shap_values.shape}")
        
        # XGBoost SHAP values (24 features, multi-class)
        print("  Computing XGBoost SHAP values...")
        self.xgb_shap_values = self.xgb_explainer.shap_values(self.X_xgb, check_additivity=False)
        if isinstance(self.xgb_shap_values, list):
            print(f"    [OK] Multi-class: {len(self.xgb_shap_values)} classes, each shape: {self.xgb_shap_values[0].shape}")
        else:
            print(f"    [OK] Shape: {self.xgb_shap_values.shape}")
    
    def generate_global_plots(self) -> None:
        """Generate global feature importance plots."""
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        
        print("\nGenerating global SHAP plots...")
        
        # Isolation Forest Summary Plot
        print("  Creating Isolation Forest SHAP Summary Plot...")
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            self.if_shap_values,
            self.X,
            feature_names=self.if_feature_cols,
            plot_type="bar",
            show=False,
        )
        plt.title("Isolation Forest - Feature Importance (SHAP)")
        plt.tight_layout()
        if_summary_file = self.plots_dir / "01_if_feature_importance.png"
        plt.savefig(if_summary_file, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"    [OK] Saved to {if_summary_file}")
        
        # Isolation Forest Violin Plot
        print("  Creating Isolation Forest SHAP Violin Plot...")
        plt.figure(figsize=(14, 8))
        shap.summary_plot(
            self.if_shap_values,
            self.X,
            feature_names=self.if_feature_cols,
            plot_type="violin",
            show=False,
        )
        plt.title("Isolation Forest - SHAP Values Distribution")
        plt.tight_layout()
        if_violin_file = self.plots_dir / "02_if_shap_values.png"
        plt.savefig(if_violin_file, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"    [OK] Saved to {if_violin_file}")
        
        print("[OK] Global plots created")
    
    def generate_local_explanations(self) -> None:
        """Generate explanations for top anomalies and attacks."""
        print("\nGenerating local explanations...")
        
        # Get IF predictions and scores
        if_predictions = self.if_model.predict(self.X)
        if_scores = -self.if_model.score_samples(self.X)
        
        # Find top anomalies
        top_anomaly_indices = np.argsort(if_scores)[-5:][::-1]
        
        print(f"  Creating force plots for top 5 anomalies...")
        
        for plot_idx, user_idx in enumerate(top_anomaly_indices):
            row = self.features_df.iloc[user_idx]
            
            # Create force plot (IF — 25 features)
            plt.figure(figsize=(14, 3))
            shap.force_plot(
                self.if_explainer.expected_value,
                self.if_shap_values[user_idx],
                self.X[user_idx],
                feature_names=self.if_feature_cols,
                matplotlib=True,
                show=False,
            )
            plt.title(f"Anomaly Detection - {row['user_id']} ({row['employee_name']}) "
                     f"Score: {if_scores[user_idx]:.3f}")
            plt.tight_layout()
            
            force_file = self.plots_dir / f"03_anomaly_{plot_idx+1}_{row['user_id']}_force_plot.png"
            plt.savefig(force_file, dpi=100, bbox_inches='tight')
            plt.close()
            print(f"    [OK] Force plot for {row['user_id']} saved")
        
        # Attacked users - XGBoost explanations
        attacked_mask = self.features_df['label'] == 1
        attacked_indices = np.where(attacked_mask)[0][:5]  # Top 5 attacked
        
        print(f"  Creating force plots for top attacked users...")
        
        for plot_idx, user_idx in enumerate(attacked_indices):
            row = self.features_df.iloc[user_idx]
            
            # Get prediction using only attacked user subset (XGBoost: 24 features)
            attacked_X_xgb = self.X_xgb[attacked_mask]
            
            # Find index of this user in the attacked subset
            attacked_user_idx = list(attacked_indices).index(user_idx)
            x_sample = attacked_X_xgb[attacked_user_idx:attacked_user_idx+1]
            
            try:
                xgb_pred = self.xgb_model.predict(x_sample)[0]
                attack_type = self.xgb_encoder.inverse_transform([xgb_pred])[0]
                
                # Create force plot (use first class SHAP values for visualization)
                if isinstance(self.xgb_shap_values, list):
                    shap_vals = self.xgb_shap_values[xgb_pred][user_idx]
                    expected_val = self.xgb_explainer.expected_value[xgb_pred]
                else:
                    shap_vals = self.xgb_shap_values[user_idx]
                    expected_val = self.xgb_explainer.expected_value
                
                plt.figure(figsize=(14, 3))
                shap.force_plot(
                    expected_val,
                    shap_vals,
                    self.X_xgb[user_idx],
                    feature_names=self.feature_cols,
                    matplotlib=True,
                    show=False,
                )
                plt.title(f"Attack Classification - {row['user_id']} ({row['employee_name']}) "
                         f"Attack: {attack_type}")
                plt.tight_layout()
                
                force_file = self.plots_dir / f"04_attack_{plot_idx+1}_{row['user_id']}_force_plot.png"
                plt.savefig(force_file, dpi=100, bbox_inches='tight')
                plt.close()
                print(f"    [OK] Force plot for attack user {row['user_id']} saved")
            except Exception as e:
                print(f"    [Warning] Could not create force plot for {row['user_id']}: {str(e)}")
                continue
        
        print("[OK] Local explanations generated")
    
    def generate_dependence_plots(self) -> None:
        """Generate dependence plots for top features."""
        print("\nGenerating dependence plots...")
        
        # Get mean absolute SHAP values for top features
        mean_abs_shap = np.abs(self.if_shap_values).mean(axis=0)
        top_feature_indices = np.argsort(mean_abs_shap)[-3:][::-1]
        
        print(f"  Creating dependence plots for top 3 features...")
        
        for plot_idx, feature_idx in enumerate(top_feature_indices):
            feature_name = self.if_feature_cols[feature_idx]
            
            plt.figure(figsize=(10, 6))
            shap.dependence_plot(
                feature_idx,
                self.if_shap_values,
                self.X,
                feature_names=self.if_feature_cols,
                show=False,
            )
            plt.title(f"Dependence Plot - {feature_name} (Isolation Forest)")
            plt.tight_layout()
            
            dep_file = self.plots_dir / f"05_dependence_{plot_idx+1}_{feature_name}.png"
            plt.savefig(dep_file, dpi=100, bbox_inches='tight')
            plt.close()
            print(f"    [OK] Dependence plot for {feature_name} saved")
        
        print("[OK] Dependence plots generated")
    
    def save_explanations(self) -> None:
        """Save SHAP explanations to CSV."""
        print(f"\nSaving explanations to {self.explanations_file}...")
        
        # Get predictions (IF uses 25-feature X)
        if_predictions = self.if_model.predict(self.X)
        if_scores = -self.if_model.score_samples(self.X)
        
        # Get attacked user data for XGBoost predictions (24-feature X_xgb)
        attacked_mask = self.features_df['label'] == 1
        attacked_X_xgb = self.X_xgb[attacked_mask]
        attacked_indices_list = np.where(attacked_mask)[0]
        
        if len(attacked_X_xgb) > 0:
            xgb_predictions = self.xgb_model.predict(attacked_X_xgb)
        
        # Create results dataframe
        results = []
        attacked_counter = 0
        
        for idx, row in self.features_df.iterrows():
            if row['label'] == 0:  # Normal user
                results.append({
                    'user_id': row['user_id'],
                    'employee_name': row['employee_name'],
                    'role': row['role'],
                    'department': row['department'],
                    'if_anomaly_score': if_scores[idx],
                    'if_is_anomaly': 1 if if_predictions[idx] == -1 else 0,
                    'true_label': 'Normal',
                    'predicted_attack': 'None',
                    'top_shap_feature': self.if_feature_cols[np.argmax(np.abs(self.if_shap_values[idx]))],
                    'top_shap_value': float(np.max(np.abs(self.if_shap_values[idx]))),
                })
            else:  # Attacked user
                try:
                    xgb_pred_idx = xgb_predictions[attacked_counter]
                    predicted_attack = self.xgb_encoder.inverse_transform([xgb_pred_idx])[0]
                    
                    if isinstance(self.xgb_shap_values, list):
                        top_shap_vals = self.xgb_shap_values[xgb_pred_idx][idx]
                    else:
                        top_shap_vals = self.xgb_shap_values[idx]
                    top_feat = self.feature_cols[np.argmax(np.abs(top_shap_vals))]
                except Exception:
                    predicted_attack = 'Unknown'
                    top_shap_vals = self.if_shap_values[idx]
                    top_feat = self.if_feature_cols[np.argmax(np.abs(top_shap_vals))]
                
                results.append({
                    'user_id': row['user_id'],
                    'employee_name': row['employee_name'],
                    'role': row['role'],
                    'department': row['department'],
                    'if_anomaly_score': if_scores[idx],
                    'if_is_anomaly': 1 if if_predictions[idx] == -1 else 0,
                    'true_label': row['attack_type'],
                    'predicted_attack': predicted_attack,
                    'top_shap_feature': top_feat,
                    'top_shap_value': float(np.max(np.abs(top_shap_vals))),
                })
                attacked_counter += 1
        
        results_df = pd.DataFrame(results)
        results_df.to_csv(self.explanations_file, index=False)
        print(f"[OK] Saved {len(results_df)} explanations")
    
    def print_summary(self) -> None:
        """Print summary statistics."""
        print("\n" + "=" * 60)
        print("SHAP EXPLAINABILITY ANALYSIS SUMMARY")
        print("=" * 60)
        
        print(f"\nGenerated Outputs:")
        print(f"  Global Feature Importance: {self.plots_dir / '01_if_feature_importance.png'}")
        print(f"  SHAP Values Distribution: {self.plots_dir / '02_if_shap_values.png'}")
        print(f"  Top 5 Anomaly Explanations: {self.plots_dir}/03_anomaly_*.png")
        print(f"  Top 5 Attack Explanations: {self.plots_dir}/04_attack_*.png")
        print(f"  Dependence Plots: {self.plots_dir}/05_dependence_*.png")
        print(f"  Explanations CSV: {self.explanations_file}")
        
        print(f"\nInterpretation Guide:")
        print(f"  - Red SHAP values indicate features push prediction toward anomaly")
        print(f"  - Blue SHAP values indicate features push prediction toward normal")
        print(f"  - Feature importance = average absolute SHAP value")
        print(f"  - Force plots show how features contribute to individual predictions")
        print("=" * 60)


def main():
    """Main execution function."""
    try:
        explainer = SHAPExplainer()
        
        # Load data and models
        explainer.load_data_and_models()
        
        # Create SHAP explainers
        explainer.create_explainers()
        
        # Compute SHAP values
        explainer.compute_shap_values()
        
        # Generate visualizations
        explainer.generate_global_plots()
        explainer.generate_local_explanations()
        explainer.generate_dependence_plots()
        
        # Save explanations
        explainer.save_explanations()
        
        # Print summary
        explainer.print_summary()
        
        print("\n" + "=" * 60)
        print("[OK] Module 7 (SHAP Explainability) completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"[ERROR] Error in SHAP Analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
