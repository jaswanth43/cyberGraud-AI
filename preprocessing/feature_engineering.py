"""
Module 4: Feature Engineering

Aggregates user-level behavioral features from events.
Generates features for machine learning models.

Features Generated:
- login_count, logout_count
- http_count, api_count, file_count
- usb_connect_count, usb_disconnect_count
- failed_login_count
- unique_devices, unique_ips, unique_resources
- active_days, avg_events_per_day
- first_login_hour, last_logout_hour
- risk_score, label, attack_type

Output: data/synthetic/features.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from generator.constants import (
    RANDOM_SEED,
    FEATURES_FILE,
    EVENTS_WITH_ATTACKS_FILE,
)


class FeatureEngineer:
    """
    Aggregates events into user-level features for ML models.
    """
    
    def __init__(
        self,
        events_file: str = EVENTS_WITH_ATTACKS_FILE,
        output_file: str = FEATURES_FILE,
        random_seed: int = RANDOM_SEED,
    ):
        """Initialize Feature Engineer."""
        self.events_file = events_file
        self.output_file = output_file
        self.random_seed = random_seed
        np.random.seed(self.random_seed)
        
        self.events_df = None
        self.features_df = None
    
    def load_events(self) -> None:
        """Load events from CSV."""
        print(f"Loading events from {self.events_file}...")
        self.events_df = pd.read_csv(self.events_file)
        print(f"[OK] Loaded {len(self.events_df)} events")
    
    def engineer_features(self) -> pd.DataFrame:
        """
        Engineer features from events.
        
        Returns:
            DataFrame with user-level features
        """
        if self.events_df is None:
            self.load_events()
        
        print("Engineering features...")
        
        # Group by user
        grouped = self.events_df.groupby('user_id')
        
        features_list = []
        
        for user_id, user_events in grouped:
            user_data = {
                'user_id': user_id,
                'employee_name': user_events['employee_name'].iloc[0],
                'role': user_events['role'].iloc[0],
                'department': user_events['department'].iloc[0],
                'office_location': user_events['office_location'].iloc[0],
            }
            
            # Event type counts
            event_counts = user_events['event_type'].value_counts().to_dict()
            user_data['login_count'] = event_counts.get('Logon', 0)
            user_data['logout_count'] = event_counts.get('Logoff', 0)
            user_data['http_count'] = event_counts.get('HTTP', 0)
            user_data['api_count'] = event_counts.get('API', 0)
            user_data['file_count'] = event_counts.get('File', 0)
            user_data['usb_connect_count'] = event_counts.get('USB Connect', 0)
            user_data['usb_disconnect_count'] = event_counts.get('USB Disconnect', 0)
            user_data['email_send_count'] = event_counts.get('Email Send', 0)
            user_data['email_receive_count'] = event_counts.get('Email Receive', 0)
            
            # Failed login count
            failed_logins = len(user_events[user_events['status'] == 'Failed'])
            user_data['failed_login_count'] = failed_logins
            user_data['failed_login_ratio'] = failed_logins / max(event_counts.get('Logon', 0), 1)
            
            # Unique devices and IPs
            user_data['unique_devices'] = user_events['assigned_device'].nunique()
            user_data['unique_ips'] = user_events['source_ip'].nunique()
            user_data['unique_resources'] = user_events['resource'].nunique()
            
            # Days active
            user_data['active_days'] = user_events['date'].nunique()
            total_events = len(user_events)
            user_data['avg_events_per_day'] = total_events / max(user_data['active_days'], 1)
            user_data['total_events'] = total_events
            
            # Hour-based features
            user_events['hour'] = pd.to_datetime(user_events['timestamp']).dt.hour
            logon_events = user_events[user_events['event_type'] == 'Logon']
            logoff_events = user_events[user_events['event_type'] == 'Logoff']
            
            user_data['first_login_hour'] = logon_events['hour'].min() if len(logon_events) > 0 else 0
            user_data['last_logout_hour'] = logoff_events['hour'].max() if len(logoff_events) > 0 else 23
            
            off_hours_count = len(user_events[(user_events['hour'] < 8) | (user_events['hour'] > 19)])
            user_data['off_hours_ratio'] = off_hours_count / max(total_events, 1)
            
            # Session features (from schema)
            user_data['avg_session_duration'] = user_events['session_duration'].mean() if 'session_duration' in user_events.columns else 0.0
            user_data['max_session_duration'] = user_events['session_duration'].max() if 'session_duration' in user_events.columns else 0.0
            
            # Command sequence entropy
            cmd_seq_str = ""
            if 'command_sequence' in user_events.columns:
                non_empty = user_events[user_events['command_sequence'].notna() & (user_events['command_sequence'] != "")]
                if len(non_empty) > 0:
                    cmd_seq_str = non_empty['command_sequence'].iloc[0]
            
            def get_entropy(s):
                if not s or not isinstance(s, str):
                    return 0.0
                tokens = s.split('|')
                if not tokens:
                    return 0.0
                val_counts = pd.Series(tokens).value_counts()
                probs = val_counts / len(tokens)
                return -np.sum(probs * np.log2(probs + 1e-9))
                
            user_data['cmd_seq_entropy'] = get_entropy(cmd_seq_str)
            
            # Risk features
            user_data['max_risk_score'] = user_events['risk_score'].max()
            user_data['mean_risk_score'] = user_events['risk_score'].mean()
            user_data['sum_risk_score'] = user_events['risk_score'].sum()
            
            # Attack labels
            user_data['label'] = user_events['label'].max()  # 1 if any attack
            user_data['attack_type'] = user_events[user_events['label'] == 1]['attack_type'].unique()
            user_data['attack_type'] = ','.join(user_data['attack_type']) if len(user_data['attack_type']) > 0 else 'Normal'
            user_data['is_attacked'] = 1 if user_data['label'] == 1 else 0
            
            # Behavioral features
            user_data['resource_diversity'] = user_events['resource'].nunique() / max(total_events, 1)
            user_data['device_diversity'] = user_data['unique_devices'] / max(user_data['login_count'], 1)
            user_data['ip_diversity'] = user_data['unique_ips'] / max(user_data['login_count'], 1)
            
            features_list.append(user_data)
        
        self.features_df = pd.DataFrame(features_list)
        print(f"[OK] Engineered features for {len(self.features_df)} users")
        
        return self.features_df
    
    def save_to_csv(self) -> None:
        """Save features to CSV."""
        if self.features_df is None:
            print("No features to save.")
            return
        
        output_path = Path(self.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"Saving features to {self.output_file}...")
        self.features_df.to_csv(self.output_file, index=False)
        print(f"[OK] Saved {len(self.features_df)} feature vectors")
    
    def print_statistics(self) -> None:
        """Print feature statistics."""
        if self.features_df is None:
            return
        
        print("\n" + "=" * 60)
        print("FEATURE ENGINEERING STATISTICS")
        print("=" * 60)
        
        normal_users = len(self.features_df[self.features_df['label'] == 0])
        attack_users = len(self.features_df[self.features_df['label'] == 1])
        
        print(f"Total Users: {len(self.features_df)}")
        print(f"Normal Users: {normal_users} ({(normal_users/len(self.features_df))*100:.1f}%)")
        print(f"Attack Users: {attack_users} ({(attack_users/len(self.features_df))*100:.1f}%)")
        
        print(f"\nFeature Statistics:")
        print(f"  Average login_count: {self.features_df['login_count'].mean():.1f}")
        print(f"  Average unique_devices: {self.features_df['unique_devices'].mean():.1f}")
        print(f"  Average unique_ips: {self.features_df['unique_ips'].mean():.1f}")
        print(f"  Average total_events: {self.features_df['total_events'].mean():.1f}")
        
        print("\nAttack Type Distribution (among attacked users):")
        if attack_users > 0:
            attack_df = self.features_df[self.features_df['label'] == 1]
            for at in attack_df['attack_type'].unique():
                count = len(attack_df[attack_df['attack_type'] == at])
                print(f"  {at}: {count}")
        
        print("=" * 60 + "\n")


def main():
    """Main function."""
    try:
        engineer = FeatureEngineer()
        engineer.engineer_features()
        engineer.save_to_csv()
        engineer.print_statistics()
        print("[OK] Module 4 (Feature Engineering) completed successfully!")
    except Exception as e:
        print(f"[ERROR] Error: {str(e)}")
        raise


if __name__ == "__main__":
    main()
