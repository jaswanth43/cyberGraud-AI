"""
Module 3: Cyber Attack Generator

Injects realistic cyber attacks into enterprise events.
Does NOT simply relabel events - generates new malicious event sequences.

Attack Types:
1. Brute Force: 15-20 failed logins within 1-2 minutes
2. Impossible Travel: Second login within 5 minutes from different country/IP
3. Device Spoofing: New login with different device fingerprint/MAC
4. Data Exfiltration: 40-60 file downloads of confidential files
5. Privilege Escalation: Non-admin accessing admin resources (AD, DB)

Output: data/synthetic/events_with_attacks.csv
"""

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Tuple

import pandas as pd

from constants import (
    ATTACK_TYPES,
    BRUTE_FORCE_FAILED_ATTEMPTS,
    BRUTE_FORCE_TIME_WINDOW_MINUTES,
    IMPOSSIBLE_TRAVEL_TIME_WINDOW_MINUTES,
    DATA_EXFILTRATION_FILE_COUNT,
    CONFIDENTIAL_FILES,
    FILE_TYPES,
    ATTACK_INJECTION_PERCENTAGE,
    RANDOM_SEED,
    EVENTS_WITH_ATTACKS_FILE,
    EVENTS_FILE,
    OFFICE_LOCATIONS,
    CREDENTIAL_STUFFING_TARGETS,
    CREDENTIAL_STUFFING_FAILURE_RATE,
    CREDENTIAL_STUFFING_TIME_WINDOW_MINUTES,
    LOW_SLOW_FILES_PER_DAY,
    LOW_SLOW_DURATION_DAYS,
    LOW_SLOW_HOUR_RANGE,
    INSIDER_DRIFT_RESOURCES_PER_WEEK,
    INSIDER_DRIFT_WEEKS,
)
from utils import (
    generate_session_id,
    generate_device_fingerprint,
    generate_mac_address,
    generate_ip_address,
)


class AttackGenerator:
    """
    Generates realistic cyber attacks by injecting malicious events into normal event streams.
    
    Attributes:
        events_file: Path to normal events CSV
        output_file: Path to output events with attacks
        random_seed: Seed for reproducibility
    """
    
    def __init__(
        self,
        events_file: str = EVENTS_FILE,
        output_file: str = EVENTS_WITH_ATTACKS_FILE,
        random_seed: int = RANDOM_SEED,
    ):
        """
        Initialize Attack Generator.
        
        Args:
            events_file: Path to normal events CSV
            output_file: Path to output events with attacks
            random_seed: Seed for reproducibility
        """
        self.events_file = events_file
        self.output_file = output_file
        self.random_seed = random_seed
        random.seed(self.random_seed)
        
        self.events = []
        self.attack_events = []
        self.user_profiles = {}
    
    def load_events(self) -> None:
        """
        Load events from CSV file.
        """
        print(f"Loading events from {self.events_file}...")
        df = pd.read_csv(self.events_file)
        self.events = df.to_dict('records')
        print(f"[OK] Loaded {len(self.events)} events")
    
    def build_user_profile_index(self) -> None:
        """
        Build an index of user profiles for attack injection.
        """
        for event in self.events:
            user_id = event['user_id']
            if user_id not in self.user_profiles:
                self.user_profiles[user_id] = {
                    'employee_name': event['employee_name'],
                    'role': event['role'],
                    'department': event['department'],
                    'manager_id': event['manager_id'],
                    'assigned_device': event['assigned_device'],
                    'device_type': event['device_type'],
                    'device_fingerprint': event['device_fingerprint'],
                    'mac_address': event['mac_address'],
                    'office_location': event['office_location'],
                }
    
    def create_attack_event(
        self,
        timestamp: datetime,
        user_id: str,
        event_type: str,
        resource: str,
        attack_type: str,
        details: str,
        risk_score: float,
        status: str = "Success",
    ) -> Dict:
        """
        Create a single attack event.
        
        Args:
            timestamp: Event timestamp
            user_id: User ID
            event_type: Type of event
            resource: Resource being accessed
            attack_type: Type of attack
            details: Attack details
            risk_score: Risk score (0-100)
            status: Event status
            
        Returns:
            Attack event dictionary
        """
        user = self.user_profiles.get(user_id, {})
        
        event = {
            "timestamp": timestamp.isoformat(),
            "date": timestamp.date().isoformat(),
            "day": (timestamp - datetime(2026, 7, 1)).days + 1,
            "session_id": generate_session_id(),
            "user_id": user_id,
            "employee_name": user.get('employee_name', 'Unknown'),
            "role": user.get('role', 'Unknown'),
            "department": user.get('department', 'Unknown'),
            "manager_id": user.get('manager_id', ''),
            "assigned_device": user.get('assigned_device', 'Unknown'),
            "device_type": user.get('device_type', 'Unknown'),
            "device_fingerprint": user.get('device_fingerprint', ''),
            "mac_address": user.get('mac_address', ''),
            "source_ip": user.get('source_ip', '0.0.0.0'),
            "office_location": user.get('office_location', 'Unknown'),
            "event_type": event_type,
            "resource": resource,
            "application": "System",
            "process_name": "System",
            "details": details,
            "status": status,
            "risk_score": risk_score,
            "label": 1,  # Malicious
            "attack_type": attack_type,
            "session_duration": 0,
            "command_sequence": f"{resource}:System",
        }
        
        return event
    
    def inject_brute_force_attack(self, user_id: str, base_time: datetime) -> List[Dict]:
        """
        Inject a Brute Force attack: 15-20 failed logins within 1-2 minutes.
        
        Args:
            user_id: User ID
            base_time: Base timestamp for attack
            
        Returns:
            List of attack events
        """
        attack_events = []
        
        num_attempts = random.randint(*BRUTE_FORCE_FAILED_ATTEMPTS)
        
        for i in range(num_attempts):
            timestamp = base_time + timedelta(seconds=random.randint(0, 120))
            
            event = self.create_attack_event(
                timestamp,
                user_id,
                event_type="Logon",
                resource="Windows",
                attack_type="Brute Force",
                details=f"Failed login attempt {i+1}/{num_attempts}",
                risk_score=85.0,
                status="Failed",
            )
            attack_events.append(event)
        
        return attack_events
    
    def inject_impossible_travel_attack(self, user_id: str, base_time: datetime) -> List[Dict]:
        """
        Inject an Impossible Travel attack: Login from different country within 5 minutes.
        
        Args:
            user_id: User ID
            base_time: Base timestamp for attack
            
        Returns:
            List of attack events
        """
        attack_events = []
        user = self.user_profiles.get(user_id, {})
        original_location = user.get('office_location', 'New York')
        
        # Get a different location
        different_locations = [loc for loc in OFFICE_LOCATIONS.keys() if loc != original_location]
        attack_location = random.choice(different_locations)
        
        # First login from original location
        timestamp1 = base_time
        event1 = self.create_attack_event(
            timestamp1,
            user_id,
            event_type="Logon",
            resource="Windows",
            attack_type="Impossible Travel",
            details=f"Login from {original_location}",
            risk_score=50.0,
        )
        attack_events.append(event1)
        
        # Second login from different location within 5 minutes
        time_offset = random.randint(1, 5) * 60  # 1-5 minutes in seconds
        timestamp2 = timestamp1 + timedelta(seconds=time_offset)
        
        # Change IP and device fingerprint for second login
        original_start, original_end, _ = OFFICE_LOCATIONS[original_location]
        attack_start, attack_end, _ = OFFICE_LOCATIONS[attack_location]
        new_ip = generate_ip_address(attack_start, attack_end)
        
        event2_dict = event1.copy()
        event2_dict['timestamp'] = timestamp2.isoformat()
        event2_dict['source_ip'] = new_ip
        event2_dict['device_fingerprint'] = generate_device_fingerprint()
        event2_dict['office_location'] = attack_location
        event2_dict['details'] = f"Login from {attack_location} - impossible travel!"
        event2_dict['risk_score'] = 90.0
        event2_dict['session_id'] = generate_session_id()
        
        attack_events.append(event2_dict)
        
        return attack_events
    
    def inject_device_spoofing_attack(self, user_id: str, base_time: datetime) -> List[Dict]:
        """
        Inject a Device Spoofing attack: Login with different device fingerprint/MAC.
        
        Args:
            user_id: User ID
            base_time: Base timestamp for attack
            
        Returns:
            List of attack events
        """
        attack_events = []
        user = self.user_profiles.get(user_id, {})
        
        # Login with spoofed device fingerprint and MAC
        timestamp = base_time
        
        event = self.create_attack_event(
            timestamp,
            user_id,
            event_type="Logon",
            resource="Windows",
            attack_type="Device Spoofing",
            details="Login from unrecognized device",
            risk_score=75.0,
        )
        
        # Spoof device attributes
        event['device_fingerprint'] = generate_device_fingerprint()
        event['mac_address'] = generate_mac_address()
        event['assigned_device'] = f"UNKNOWN-DEV-{random.randint(1000, 9999)}"
        
        attack_events.append(event)
        
        return attack_events
    
    def inject_data_exfiltration_attack(self, user_id: str, base_time: datetime) -> List[Dict]:
        """
        Inject a Data Exfiltration attack: 40-60 downloads of confidential files.
        
        Args:
            user_id: User ID
            base_time: Base timestamp for attack
            
        Returns:
            List of attack events
        """
        attack_events = []
        
        num_files = random.randint(*DATA_EXFILTRATION_FILE_COUNT)
        
        for i in range(num_files):
            timestamp = base_time + timedelta(seconds=random.randint(0, 600))  # Within 10 minutes
            
            file_name = random.choice(CONFIDENTIAL_FILES)
            file_ext = random.choice(FILE_TYPES)
            resource = f"{file_name}{file_ext}"
            
            event = self.create_attack_event(
                timestamp,
                user_id,
                event_type="File",
                resource=resource,
                attack_type="Data Exfiltration",
                details=f"Confidential file download: {resource}",
                risk_score=95.0,
            )
            attack_events.append(event)
        
        return attack_events
    
    def inject_privilege_escalation_attack(self, user_id: str, base_time: datetime) -> List[Dict]:
        """
        Inject a Privilege Escalation attack: Non-admin accessing admin resources.
        
        Args:
            user_id: User ID
            base_time: Base timestamp for attack
            
        Returns:
            List of attack events
        """
        attack_events = []
        user = self.user_profiles.get(user_id, {})
        
        # Only inject if user is not already an admin
        if user.get('role') == 'Admin':
            return attack_events
        
        admin_resources = [
            "Active Directory",
            "Database",
            "Server",
            "Admin Console",
        ]
        
        # Generate 5-8 admin resource access events
        num_events = random.randint(5, 8)
        
        for i in range(num_events):
            timestamp = base_time + timedelta(seconds=random.randint(0, 300))
            resource = random.choice(admin_resources)
            
            event = self.create_attack_event(
                timestamp,
                user_id,
                event_type="API",
                resource=resource,
                attack_type="Privilege Escalation",
                details=f"Non-admin access to {resource}",
                risk_score=88.0,
            )
            attack_events.append(event)
        
        return attack_events

    def inject_credential_stuffing_attack(self, user_id: str, base_time: datetime) -> List[Dict]:
        """
        Inject a Credential Stuffing attack: Many target user_ids, single source IP, high failure rate.
        """
        attack_events = []
        attacker_ip = generate_ip_address("198.51.100.0", "198.51.100.255")
        
        # Select multiple targets (including the selected user_id)
        other_users = [uid for uid in self.user_profiles.keys() if uid != user_id]
        num_targets = random.randint(*CREDENTIAL_STUFFING_TARGETS)
        target_ids = [user_id] + random.sample(other_users, min(num_targets - 1, len(other_users)))
        
        for idx, target_id in enumerate(target_ids):
            # 2-3 attempts per target
            num_attempts = random.randint(2, 3)
            for attempt in range(num_attempts):
                timestamp = base_time + timedelta(seconds=random.randint(0, CREDENTIAL_STUFFING_TIME_WINDOW_MINUTES * 60))
                
                # High failure rate: randomly success/fail based on constant
                is_failed = random.random() < CREDENTIAL_STUFFING_FAILURE_RATE
                status = "Failed" if is_failed else "Success"
                risk = 80.0 if is_failed else 95.0
                
                event = self.create_attack_event(
                    timestamp,
                    target_id,
                    event_type="Logon",
                    resource="Windows",
                    attack_type="Credential Stuffing",
                    details=f"Credential stuffing attempt from {attacker_ip} ({status})",
                    risk_score=risk,
                    status=status,
                )
                event['source_ip'] = attacker_ip
                attack_events.append(event)
                
        return attack_events

    def inject_low_and_slow_exfiltration_attack(self, user_id: str, base_time: datetime) -> List[Dict]:
        """
        Inject a Low-and-Slow Exfiltration attack: off-hours file accesses spread out over weeks.
        """
        attack_events = []
        
        duration = random.randint(*LOW_SLOW_DURATION_DAYS)
        # Select start day (days 1 to 10)
        start_day = random.randint(1, 10)
        
        for d in range(duration):
            day_idx = start_day + d
            if day_idx > 30:
                break
                
            # Random off-hours time on this day
            hour = random.choice([23, 0, 1, 2, 3, 4])
            timestamp = datetime(2026, 7, 1) + timedelta(
                days=day_idx,
                hours=hour,
                minutes=random.randint(0, 59),
                seconds=random.randint(0, 59),
            )
            
            num_files = random.randint(*LOW_SLOW_FILES_PER_DAY)
            for i in range(num_files):
                timestamp_offset = timestamp + timedelta(minutes=i * random.randint(1, 5))
                file_name = random.choice(CONFIDENTIAL_FILES)
                file_ext = random.choice(FILE_TYPES)
                resource = f"{file_name}{file_ext}"
                
                event = self.create_attack_event(
                    timestamp_offset,
                    user_id,
                    event_type="File",
                    resource=resource,
                    attack_type="Low-and-Slow Exfiltration",
                    details=f"Gradual off-hours access: {resource}",
                    risk_score=65.0, # Subtle, low risk score per event
                )
                attack_events.append(event)
                
        return attack_events

    def inject_insider_drift_attack(self, user_id: str, base_time: datetime) -> List[Dict]:
        """
        Inject an Insider Drift attack (edge case): legitimate user slowly expanding resource footprint.
        """
        attack_events = []
        
        weeks = random.randint(*INSIDER_DRIFT_WEEKS)
        new_resources = ["Financial DB", "Audit Log Server", "Source Repository Beta", "Admin AD Domain"]
        
        for w in range(weeks):
            # Accesses 1-2 new resources during the week
            num_res = random.randint(*INSIDER_DRIFT_RESOURCES_PER_WEEK)
            res_to_access = random.sample(new_resources, num_res)
            
            for resource in res_to_access:
                # Random time in that week
                day_offset = w * 7 + random.randint(0, 6)
                hour = random.randint(9, 17) # during work hours (looks legitimate!)
                timestamp = datetime(2026, 7, 1) + timedelta(
                    days=day_offset,
                    hours=hour,
                    minutes=random.randint(0, 59),
                )
                
                event = self.create_attack_event(
                    timestamp,
                    user_id,
                    event_type="API" if "DB" in resource or "Domain" in resource else "File",
                    resource=resource,
                    attack_type="Insider Drift",
                    details=f"Slow expansion of resource access: {resource}",
                    risk_score=45.0, # Ambiguous score
                )
                attack_events.append(event)
                
        return attack_events
    
    def inject_attacks(self) -> List[Dict]:
        """
        Inject attacks into the event stream.
        
        Returns:
            List of all events including attacks
        """
        if not self.events:
            self.load_events()
        
        self.build_user_profile_index()
        
        # Select users to attack
        num_users = len(self.user_profiles)
        num_attack_users = max(1, int(num_users * ATTACK_INJECTION_PERCENTAGE))
        attack_user_ids = random.sample(list(self.user_profiles.keys()), num_attack_users)
        
        print(f"Injecting attacks for {len(attack_user_ids)} users...")
        
        # For each attack user, randomly select an attack type and inject it
        for user_idx, user_id in enumerate(attack_user_ids):
            # Randomly select a day and time for the attack
            attack_day = random.randint(5, 25)  # Days 5-25
            attack_hour = random.randint(9, 16)  # During work hours
            
            base_time = datetime(2026, 7, 1) + timedelta(
                days=attack_day,
                hours=attack_hour,
                minutes=random.randint(0, 59),
            )
            
            # Randomly select attack type
            attack_type = random.choice(ATTACK_TYPES)
            
            if attack_type == "Brute Force":
                new_events = self.inject_brute_force_attack(user_id, base_time)
            elif attack_type == "Impossible Travel":
                new_events = self.inject_impossible_travel_attack(user_id, base_time)
            elif attack_type == "Device Spoofing":
                new_events = self.inject_device_spoofing_attack(user_id, base_time)
            elif attack_type == "Data Exfiltration":
                new_events = self.inject_data_exfiltration_attack(user_id, base_time)
            elif attack_type == "Privilege Escalation":
                new_events = self.inject_privilege_escalation_attack(user_id, base_time)
            elif attack_type == "Credential Stuffing":
                new_events = self.inject_credential_stuffing_attack(user_id, base_time)
            elif attack_type == "Low-and-Slow Exfiltration":
                new_events = self.inject_low_and_slow_exfiltration_attack(user_id, base_time)
            elif attack_type == "Insider Drift":
                new_events = self.inject_insider_drift_attack(user_id, base_time)
            else:
                new_events = []
            
            self.attack_events.extend(new_events)
            
            if (user_idx + 1) % 5 == 0:
                print(f"  Injected attacks for {user_idx + 1}/{len(attack_user_ids)} users")
        
        print(f"[OK] Injected {len(self.attack_events)} attack events")
        
        # Combine normal and attack events
        combined_events = self.events + self.attack_events
        
        # Sort by timestamp
        combined_events = sorted(combined_events, key=lambda x: x['timestamp'])
        
        # Add label and attack_type to normal events
        for event in combined_events:
            if 'label' not in event:
                event['label'] = 0  # Normal
            if 'attack_type' not in event:
                event['attack_type'] = 'Normal'
        
        return combined_events
    
    def save_to_csv(self, events: List[Dict]) -> None:
        """
        Save events with attacks to CSV file.
        
        Args:
            events: List of events including attacks
        """
        output_path = Path(self.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"Saving events with attacks to {self.output_file}...")
        
        headers = [
            "timestamp", "date", "day", "session_id", "user_id", "employee_name",
            "role", "department", "manager_id", "assigned_device", "device_type",
            "device_fingerprint", "mac_address", "source_ip", "office_location",
            "event_type", "resource", "application", "process_name", "details",
            "status", "risk_score", "label", "attack_type", "session_duration", "command_sequence",
        ]
        
        with open(self.output_file, mode='w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=headers, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(events)
        
        print(f"[OK] Saved {len(events)} events with attacks to {self.output_file}")
    
    def print_statistics(self, events: List[Dict]) -> None:
        """
        Print statistics about events with attacks.
        
        Args:
            events: List of events
        """
        print("\n" + "=" * 60)
        print("ATTACK INJECTION STATISTICS")
        print("=" * 60)
        
        total_events = len(events)
        attack_events = sum(1 for e in events if e.get('label', 0) == 1)
        normal_events = total_events - attack_events
        
        print(f"Total Events: {total_events}")
        print(f"Normal Events: {normal_events} ({(normal_events/total_events)*100:.1f}%)")
        print(f"Attack Events: {attack_events} ({(attack_events/total_events)*100:.1f}%)")
        
        print("\nAttack Type Distribution:")
        attack_types = {}
        for event in events:
            if event.get('label', 0) == 1:
                at = event.get('attack_type', 'Unknown')
                attack_types[at] = attack_types.get(at, 0) + 1
        
        for at in sorted(attack_types.keys()):
            count = attack_types[at]
            print(f"  {at:25s}: {count:5d}")
        
        print("=" * 60 + "\n")


def main():
    """
    Main function to inject attacks and save events.
    """
    try:
        # Create generator
        generator = AttackGenerator(
            events_file=EVENTS_FILE,
            output_file=EVENTS_WITH_ATTACKS_FILE,
            random_seed=RANDOM_SEED,
        )
        
        # Inject attacks
        events_with_attacks = generator.inject_attacks()
        
        # Save to CSV
        generator.save_to_csv(events_with_attacks)
        
        # Print statistics
        generator.print_statistics(events_with_attacks)
        
        print("[OK] Module 3 (Attack Generator) completed successfully!")
        
    except Exception as e:
        print(f"[ERROR] Error in Attack Generator: {str(e)}")
        raise


if __name__ == "__main__":
    main()
