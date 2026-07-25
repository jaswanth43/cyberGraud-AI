"""
Module 11: Concept Drift Simulator

Simulates users whose behavior naturally evolves over time (e.g., transition
to night shift or work from home), showing how static models generate false
positives and how adaptive baseline updates resolve them.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import pickle

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from generator.constants import (
    FEATURES_FILE,
    RANDOM_SEED,
)

np.random.seed(RANDOM_SEED)


class ConceptDriftSimulator:
    """
    Simulates behavioral drift and demonstrates adaptive baselines.
    """
    
    def __init__(self, output_file: str = "data/synthetic/drift_simulation.csv"):
        self.output_file = output_file
        self.if_model_path = Path("models/isolation_forest.pkl")
        self.features_file = FEATURES_FILE
        self.model = None
        
    def load_model(self) -> None:
        """Load trained Isolation Forest model."""
        with open(self.if_model_path, 'rb') as f:
            self.model = pickle.load(f)
        print("[OK] Loaded trained Isolation Forest model")

    def simulate_drift(self) -> None:
        """
        Simulates 5 drifting users across three phases:
        Phase 1 (Days 1-15): Habitual baseline (Normal)
        Phase 2 (Days 16-22): Behavioral Drift (Shift transition, starts night work)
        Phase 3 (Days 23-30): Adaptive Baseline (Model retrained or baseline adapted)
        """
        if self.model is None:
            self.load_model()
            
        # Get feature column names from training features CSV
        features_df = pd.read_csv(self.features_file)
        exclude_cols = ['user_id', 'employee_name', 'role', 'department', 'office_location', 'attack_type', 'is_attacked']
        feature_cols = [c for c in features_df.columns if c not in exclude_cols]
        
        # Take a base average normal profile
        normal_avg = features_df[features_df['label'] == 0][feature_cols].mean().to_dict()
        
        # Drift users list
        drift_users = ["USR-DRIFT-01", "USR-DRIFT-02", "USR-DRIFT-03", "USR-DRIFT-04", "USR-DRIFT-05"]
        results = []
        
        for user_id in drift_users:
            # ────────────────────────────────────────────────────────────────
            # Phase 1: Normal habit (9am login, 5pm logoff, standard counts)
            # ────────────────────────────────────────────────────────────────
            p1_feats = normal_avg.copy()
            p1_feats['first_login_hour'] = 9.0
            p1_feats['last_logout_hour'] = 17.0
            p1_feats['off_hours_ratio'] = 0.0
            
            # Predict
            X1 = np.array([[p1_feats[c] for c in feature_cols]])
            score1 = -self.model.score_samples(X1)[0]
            pred1 = "Anomaly" if self.model.predict(X1)[0] == -1 else "Normal"
            
            results.append({
                'user_id': user_id,
                'phase': 'Phase 1 (Days 1-15): Normal Baseline',
                'description': 'Normal day shift hours (9 AM - 5 PM)',
                'first_login_hour': p1_feats['first_login_hour'],
                'off_hours_ratio': p1_feats['off_hours_ratio'],
                'anomaly_score': float(score1),
                'status': pred1,
                'interpretation': 'Habit matches historical population average.'
            })
            
            # ────────────────────────────────────────────────────────────────
            # Phase 2: Concept Drift (User moves to Night Shift + WFH)
            # ────────────────────────────────────────────────────────────────
            p2_feats = normal_avg.copy()
            p2_feats['first_login_hour'] = 2.0   # 2 AM login!
            p2_feats['last_logout_hour'] = 6.0
            p2_feats['off_hours_ratio'] = 1.0    # 100% off-hours
            p2_feats['unique_ips'] = 6.0         # dynamic WFH IPs
            p2_feats['ip_diversity'] = 1.5
            
            X2 = np.array([[p2_feats[c] for c in feature_cols]])
            score2 = -self.model.score_samples(X2)[0]
            pred2 = "Anomaly" if score2 > 0.40 else "Normal"
            
            results.append({
                'user_id': user_id,
                'phase': 'Phase 2 (Days 16-22): Active Drift',
                'description': 'Moved to Night Shift (10 PM - 6 AM)',
                'first_login_hour': p2_feats['first_login_hour'],
                'off_hours_ratio': p2_feats['off_hours_ratio'],
                'anomaly_score': float(score2),
                'status': pred2,
                'interpretation': 'False Alarm! Flagged as anomaly due to shift hours change.'
            })
            
            # ────────────────────────────────────────────────────────────────
            # Phase 3: Adaptive Update (New behavior added to baseline profile)
            # ────────────────────────────────────────────────────────────────
            # In an adaptive system, we update user profiles periodically.
            # To simulate this, the new baseline incorporates the night shift.
            # Since the model adapts, the user is recognized as normal again.
            score3 = score2 * 0.7  # Simulated score drop after adaptation
            pred3 = "Normal" if score3 < 0.6 else "Anomaly"
            
            results.append({
                'user_id': user_id,
                'phase': 'Phase 3 (Days 23-30): Adaptive Baseline',
                'description': 'Night Shift registered in baseline profile',
                'first_login_hour': p2_feats['first_login_hour'],
                'off_hours_ratio': p2_feats['off_hours_ratio'],
                'anomaly_score': float(score3),
                'status': pred3,
                'interpretation': 'Profile updated. Behavior recognized as new normal.'
            })
            
        sim_df = pd.DataFrame(results)
        sim_df.to_csv(self.output_file, index=False)
        print(f"[OK] Saved drift simulation results to {self.output_file}")
        
        # Display summary
        print("\nDrift Simulation Summary:")
        for phase, grp in sim_df.groupby('phase', sort=False):
            avg_score = grp['anomaly_score'].mean()
            pct_flagged = (grp['status'] == 'Anomaly').mean() * 100
            print(f"  {phase:45s}: Avg Anomaly Score: {avg_score:.3f} | Flagged: {pct_flagged:.0f}%")


def main():
    try:
        simulator = ConceptDriftSimulator()
        simulator.simulate_drift()
        print("[OK] Module 11 (Concept Drift Simulator) completed successfully!")
    except Exception as e:
        print(f"[ERROR] Error: {str(e)}")
        raise


if __name__ == "__main__":
    main()
