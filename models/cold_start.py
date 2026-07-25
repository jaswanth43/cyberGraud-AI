"""
Module 10: Cold-Start Handler

Builds historical role-based baselines to evaluate new users/devices
who do not have an individual behavior history.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import pickle
from typing import Dict, Any, Tuple

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from generator.constants import (
    FEATURES_FILE,
    COLD_START_SCORES_FILE,
    RANDOM_SEED,
)

np.random.seed(RANDOM_SEED)

# Numeric features used to profile roles
PROFILING_FEATURES = [
    "login_count", "failed_login_count", "failed_login_ratio", "http_count",
    "api_count", "file_count", "usb_connect_count", "unique_devices",
    "unique_ips", "unique_resources", "avg_session_duration", "max_session_duration",
    "off_hours_ratio", "cmd_seq_entropy"
]


class ColdStartHandler:
    """
    Handles cold-start scoring using role-based population distribution averages.
    """
    
    def __init__(self, features_file: str = FEATURES_FILE, output_file: str = COLD_START_SCORES_FILE):
        self.features_file = features_file
        self.output_file = output_file
        self.profiles_path = Path("models/cold_start_profiles.pkl")
        self.features_df = None
        self.role_profiles = {}
        
    def load_features(self) -> None:
        """Load feature vectors."""
        print(f"Loading features from {self.features_file}...")
        self.features_df = pd.read_csv(self.features_file)
        
    def build_role_profiles(self) -> None:
        """
        Build mean and std dev baselines per role using normal user data.
        """
        if self.features_df is None:
            self.load_features()
            
        print("Building role behavioral profiles...")
        # Train only on NORMAL users to represent benign baselines
        normal_df = self.features_df[self.features_df['label'] == 0]
        
        roles = normal_df['role'].unique()
        for role in roles:
            role_df = normal_df[normal_df['role'] == role]
            
            profile = {}
            for col in PROFILING_FEATURES:
                if col in role_df.columns:
                    mean = float(role_df[col].mean())
                    std = float(role_df[col].std())
                    # Avoid extremely small std dev which blows up Z-score
                    min_std = max(1.0, 0.1 * abs(mean))
                    if std < min_std or np.isnan(std):
                        std = min_std
                    profile[col] = {'mean': mean, 'std': std}
                    
            self.role_profiles[role] = profile
            print(f"  [OK] Profiler created for role: {role} (based on {len(role_df)} baseline users)")
            
        # Save profiles
        self.profiles_path.parent.mkdir(exist_ok=True)
        with open(self.profiles_path, 'wb') as f:
            pickle.dump(self.role_profiles, f)
        print(f"[OK] Saved role profiles to {self.profiles_path}")

    def score_activity(self, role: str, activity_data: Dict[str, float]) -> Tuple[float, Dict[str, float], bool]:
        """
        Score a new user's activity against their role-based baseline.
        
        Args:
            role: The role profile to compare against.
            activity_data: Dictionary of feature-value pairs.
            
        Returns:
            Tuple of (overall_risk_score, dictionary_of_z_scores, is_anomaly)
        """
        if not self.role_profiles:
            with open(self.profiles_path, 'rb') as f:
                self.role_profiles = pickle.load(f)
                
        profile = self.role_profiles.get(role)
        if not profile:
            # Fallback if role is unseen: use general average of all profiles
            profile = self.role_profiles.get('Employee', {})
            
        z_scores = {}
        high_deviations = 0
        
        # Cumulative features over 30 days that need to be scaled down to 1-day baseline
        cumulative_features = [
            "login_count", "failed_login_count", "http_count", "api_count",
            "file_count", "usb_connect_count", "unique_devices", "unique_ips",
            "unique_resources"
        ]
        
        for col, stats in profile.items():
            val = activity_data.get(col, 0.0)
            
            mean = stats['mean']
            std = stats['std']
            
            if col in cumulative_features:
                mean = mean / 30.0
                std = max(1.0, std / np.sqrt(30.0))  # Scale std dev by sqrt(30) since variance scales linearly
                
            z = (val - mean) / std
            z_scores[col] = float(z)
            # Only flag as deviation if it exceeds baseline (Z > 3.0)
            if z > 3.0:
                high_deviations += 1
                
        # Calculate risk score based on positive z-scores (excessive behavior)
        pos_z_values = [v for v in z_scores.values() if v > 0]
        max_pos_z = float(max(pos_z_values) if pos_z_values else 0.0)
        overall_risk = min(100.0, max_pos_z * 15.0)  # Map to 0-100 scale
        
        # Flag as anomaly if there is a massive deviation (Z > 4.5) or multiple high deviations
        is_anomaly = high_deviations >= 2 or overall_risk > 70.0
        
        return overall_risk, z_scores, is_anomaly

    def simulate_cold_start_users(self) -> None:
        """
        Simulates 5 brand-new users (cold-start) on their 1st day.
        4 normal profiles and 1 compromised profile.
        """
        print("\nSimulating new cold-start users (1st day activity)...")
        
        new_users = [
            # 1. Normal Employee (consistent with profile)
            {
                'user_id': 'USR-NEW-01',
                'name': 'Alice Smith',
                'role': 'Employee',
                'department': 'HR',
                'activity': {
                    'login_count': 1.0, 'failed_login_count': 0.0, 'failed_login_ratio': 0.0,
                    'http_count': 12.0, 'api_count': 2.0, 'file_count': 4.0, 'usb_connect_count': 0.0,
                    'unique_devices': 1.0, 'unique_ips': 1.0, 'unique_resources': 3.0,
                    'avg_session_duration': 480.0, 'max_session_duration': 480.0,
                    'off_hours_ratio': 0.0, 'cmd_seq_entropy': 1.2
                },
                'expected': 'Normal'
            },
            # 2. Normal Developer (consistent with Developer profile)
            {
                'user_id': 'USR-NEW-02',
                'name': 'Bob Miller',
                'role': 'Developer',
                'department': 'Engineering',
                'activity': {
                    'login_count': 1.0, 'failed_login_count': 0.0, 'failed_login_ratio': 0.0,
                    'http_count': 6.0, 'api_count': 4.0, 'file_count': 4.0, 'usb_connect_count': 0.0,
                    'unique_devices': 1.0, 'unique_ips': 1.0, 'unique_resources': 3.0,
                    'avg_session_duration': 480.0, 'max_session_duration': 480.0,
                    'off_hours_ratio': 0.0, 'cmd_seq_entropy': 1.8
                },
                'expected': 'Normal'
            },
            # 3. Compromised Employee (looks normal but has brute force + off-hours file access)
            {
                'user_id': 'USR-NEW-03',
                'name': 'Charlie Ransom',
                'role': 'Employee',
                'department': 'Sales',
                'activity': {
                    'login_count': 18.0, 'failed_login_count': 15.0, 'failed_login_ratio': 0.83,
                    'http_count': 2.0, 'api_count': 0.0, 'file_count': 50.0, 'usb_connect_count': 4.0,
                    'unique_devices': 2.0, 'unique_ips': 3.0, 'unique_resources': 15.0,
                    'avg_session_duration': 45.0, 'max_session_duration': 120.0,
                    'off_hours_ratio': 0.85, 'cmd_seq_entropy': 3.2
                },
                'expected': 'Anomaly (Credential Stuffing/Exfiltration)'
            },
            # 4. Normal Admin
            {
                'user_id': 'USR-NEW-04',
                'name': 'Diana Prince',
                'role': 'Admin',
                'department': 'IT',
                'activity': {
                    'login_count': 1.0, 'failed_login_count': 0.0, 'failed_login_ratio': 0.0,
                    'http_count': 4.0, 'api_count': 3.0, 'file_count': 2.0, 'usb_connect_count': 0.0,
                    'unique_devices': 1.0, 'unique_ips': 1.0, 'unique_resources': 3.0,
                    'avg_session_duration': 480.0, 'max_session_duration': 480.0,
                    'off_hours_ratio': 0.0, 'cmd_seq_entropy': 1.9
                },
                'expected': 'Normal'
            },
            # 5. Normal Service Account (consistent with low interactive logins, high APIs)
            {
                'user_id': 'USR-NEW-05',
                'name': 'SVC-Billing-Collector',
                'role': 'Service Account',
                'department': 'Finance',
                'activity': {
                    'login_count': 0.0, 'failed_login_count': 0.0, 'failed_login_ratio': 0.0,
                    'http_count': 0.0, 'api_count': 6.0, 'file_count': 1.0, 'usb_connect_count': 0.0,
                    'unique_devices': 1.0, 'unique_ips': 1.0, 'unique_resources': 1.0,
                    'avg_session_duration': 1440.0, 'max_session_duration': 1440.0,
                    'off_hours_ratio': 0.5, 'cmd_seq_entropy': 0.5
                },
                'expected': 'Normal'
            }
        ]
        
        sim_results = []
        for user in new_users:
            risk, z_scores, is_anomaly = self.score_activity(user['role'], user['activity'])
            
            # Find the top contributor to the risk
            top_feature = max(z_scores, key=lambda k: abs(z_scores[k]))
            top_z = z_scores[top_feature]
            
            print(f"  New User: {user['user_id']} ({user['name']}) - Role: {user['role']}")
            print(f"    Expected: {user['expected']} | Assigned Risk Score: {risk:.1f} | Flagged: {is_anomaly}")
            print(f"    Top Driver: {top_feature} (Z-Score: {top_z:.2f})")
            
            sim_results.append({
                'user_id': user['user_id'],
                'employee_name': user['name'],
                'role': user['role'],
                'department': user['department'],
                'cold_start_risk_score': risk,
                'is_anomaly': 1 if is_anomaly else 0,
                'top_contributing_feature': top_feature,
                'top_feature_deviation': top_z,
                'expected_label': user['expected']
            })
            
        sim_df = pd.DataFrame(sim_results)
        sim_df.to_csv(self.output_file, index=False)
        print(f"[OK] Saved cold-start evaluation results to {self.output_file}")


def main():
    try:
        handler = ColdStartHandler()
        handler.build_role_profiles()
        handler.simulate_cold_start_users()
        print("[OK] Module 10 (Cold-Start Handler) completed successfully!")
    except Exception as e:
        print(f"[ERROR] Error: {str(e)}")
        raise


if __name__ == "__main__":
    main()
