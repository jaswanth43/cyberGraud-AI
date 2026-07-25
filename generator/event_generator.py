"""
Module 2: Enterprise Event Generator

Generates 30 days of realistic enterprise activity for each user.
Each user performs login, normal activities throughout the day, and logout.
Generates 10-25 events per user per day with realistic role-based behavior.

Events include:
- Logon/Logoff
- HTTP (web browsing)
- File access
- API calls
- USB device connections

Output: data/synthetic/events.csv
"""

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Tuple
import sys

import pandas as pd

from constants import (
    NUM_DAYS,
    EVENTS_PER_USER_PER_DAY,
    EVENT_TYPES,
    ROLE_RESOURCE_ACCESS,
    APPLICATIONS,
    PROCESS_NAMES,
    FILE_TYPES,
    RANDOM_SEED,
    EVENTS_FILE,
    USER_PROFILES_FILE,
)
from utils import (
    generate_session_id,
    random_choice_from_list,
)


class EventGenerator:
    """
    Generates realistic enterprise events for user profiles.
    
    Attributes:
        user_profiles_file: Path to user profiles CSV
        output_file: Path to output events CSV
        num_days: Number of days to simulate
        random_seed: Seed for reproducibility
    """
    
    def __init__(
        self,
        user_profiles_file: str = USER_PROFILES_FILE,
        output_file: str = EVENTS_FILE,
        num_days: int = NUM_DAYS,
        random_seed: int = RANDOM_SEED,
    ):
        """
        Initialize Event Generator.
        
        Args:
            user_profiles_file: Path to user profiles CSV
            output_file: Path to output events CSV
            num_days: Number of days to simulate
            random_seed: Seed for reproducibility
        """
        self.user_profiles_file = user_profiles_file
        self.output_file = output_file
        self.num_days = num_days
        self.random_seed = random_seed
        random.seed(self.random_seed)
        
        self.user_profiles = []
        self.events = []
    
    def load_user_profiles(self) -> None:
        """
        Load user profiles from CSV file.
        """
        print(f"Loading user profiles from {self.user_profiles_file}...")
        self.user_profiles = pd.read_csv(self.user_profiles_file).to_dict('records')
        print(f"[OK] Loaded {len(self.user_profiles)} user profiles")
    
    def get_role_resources(self, role: str) -> List[str]:
        """
        Get resources accessible by a role.
        
        Args:
            role: User role
            
        Returns:
            List of accessible resources
        """
        return ROLE_RESOURCE_ACCESS.get(role, ["Email"])
    
    def get_role_applications(self, role: str) -> List[str]:
        """
        Get applications used by a role.
        
        Args:
            role: User role
            
        Returns:
            List of applications
        """
        return APPLICATIONS.get(role, ["Chrome"])
    
    def get_role_processes(self, role: str) -> List[str]:
        """
        Get process names for a role.
        
        Args:
            role: User role
            
        Returns:
            List of process names
        """
        return PROCESS_NAMES.get(role, ["chrome.exe"])
    
    def generate_event(
        self,
        timestamp: datetime,
        user: Dict,
        event_type: str,
        resource: str = None,
        application: str = None,
        process_name: str = None,
        details: str = None,
    ) -> Dict:
        """
        Generate a single event record.
        
        Args:
            timestamp: Event timestamp
            user: User profile dictionary
            event_type: Type of event
            resource: Resource accessed (optional)
            application: Application used (optional)
            process_name: Process name (optional)
            details: Additional details (optional)
            
        Returns:
            Event dictionary
        """
        if resource is None:
            resources = self.get_role_resources(user['role'])
            resource = random.choice(resources)
        
        if application is None:
            applications = self.get_role_applications(user['role'])
            application = random.choice(applications)
        
        if process_name is None:
            processes = self.get_role_processes(user['role'])
            process_name = random.choice(processes)
        
        event = {
            "timestamp": timestamp.isoformat(),
            "date": timestamp.date().isoformat(),
            "day": (timestamp - datetime(2026, 7, 1)).days + 1,
            "session_id": generate_session_id(),
            "user_id": user['user_id'],
            "employee_name": user['employee_name'],
            "role": user['role'],
            "department": user['department'],
            "manager_id": user['manager_id'],
            "assigned_device": user['assigned_device'],
            "device_type": user['device_type'],
            "device_fingerprint": user['device_fingerprint'],
            "mac_address": user['mac_address'],
            "source_ip": user['office_ip'] if random.random() > 0.2 else user['home_ip'],
            "office_location": user['office_location'],
            "event_type": event_type,
            "resource": resource,
            "application": application,
            "process_name": process_name,
            "details": details or "",
            "status": "Success",
            "risk_score": 0,
            "session_duration": 0,      # filled in after logoff is known
            "command_sequence": "",     # filled in after daily events are complete
        }
        
        return event
    
    def generate_daily_events(
        self,
        user: Dict,
        day_index: int,
        base_date: datetime,
    ) -> List[Dict]:
        """
        Generate all events for a user on a specific day.
        
        Args:
            user: User profile dictionary
            day_index: Day index (0-based)
            base_date: Base date for simulation
            
        Returns:
            List of events for the day
        """
        day_events = []
        current_day = base_date + timedelta(days=day_index)
        
        work_start = int(user['work_start'])
        work_end = int(user['work_end'])
        
        # Generate logon event
        logon_time = current_day.replace(
            hour=work_start,
            minute=random.randint(0, 20),
            second=random.randint(0, 59),
        )
        day_events.append(
            self.generate_event(
                logon_time,
                user,
                event_type="Logon",
                resource="Windows",
                details="User login to workstation",
            )
        )
        
        # Generate activity events
        num_events = random.randint(
            EVENTS_PER_USER_PER_DAY[0],
            EVENTS_PER_USER_PER_DAY[1],
        )
        
        current_time = logon_time
        
        for _ in range(num_events):
            # Random time between events (5-40 minutes)
            minutes_offset = random.randint(5, 40)
            current_time += timedelta(minutes=minutes_offset)
            
            # Make sure event is still during work hours
            if current_time.hour >= work_end:
                break
            
            # Randomly select event type with role-appropriate distribution
            event_weights = {
                "HTTP": 0.40,
                "File": 0.25,
                "API": 0.20,
                "Email Send": 0.08,
                "Email Receive": 0.04,
                "Print": 0.02,
                "USB Connect": 0.01,
            }
            
            # Filter events by role appropriateness
            if user['role'] in ["Service Account", "Edge Device"]:
                event_weights = {
                    "API": 0.60,
                    "File": 0.25,
                    "HTTP": 0.15,
                }
            elif user['role'] == "Developer":
                event_weights = {
                    "HTTP": 0.35,
                    "API": 0.35,
                    "File": 0.25,
                    "USB Connect": 0.05,
                }
            
            # Weighted random selection
            event_type = random.choices(
                list(event_weights.keys()),
                weights=list(event_weights.values()),
            )[0]
            
            # Generate appropriate details based on event type
            if event_type == "HTTP":
                websites = [
                    "github.com", "stackoverflow.com", "microsoft.com",
                    "google.com", "company-intranet.com", "slack.com",
                ]
                resource = random.choice(websites)
                details = f"Browsing to {resource}"
            
            elif event_type == "File":
                file_ext = random.choice(FILE_TYPES)
                file_name = random.choice([
                    "Report", "Document", "Spreadsheet", "Presentation",
                    "Log", "Configuration", "Database",
                ])
                resource = f"{file_name}{file_ext}"
                details = f"File access: {resource}"
            
            elif event_type == "API":
                resource = random.choice([
                    "CRM API", "HR API", "Payroll API", "Inventory API",
                    "Authentication API", "Database API",
                ])
                details = f"API call to {resource}"
            
            elif event_type in ["Email Send", "Email Receive"]:
                resource = "Email"
                details = f"{event_type} email"
            
            elif event_type == "Print":
                resource = "Printer"
                details = "Document printed"
            
            elif event_type == "USB Connect":
                resource = f"USB{random.randint(1,5)}"
                details = f"USB device connected: {resource}"
            
            else:
                resource = "Unknown"
                details = "Event"
            
            day_events.append(
                self.generate_event(
                    current_time,
                    user,
                    event_type=event_type,
                    resource=resource,
                    details=details,
                )
            )
        
        # Generate logoff event
        logoff_time = current_day.replace(
            hour=work_end,
            minute=random.randint(0, 30),
            second=random.randint(0, 59),
        )
        
        # Make sure logoff is after last activity
        if logoff_time <= current_time:
            logoff_time = current_time + timedelta(minutes=5)
        
        day_events.append(
            self.generate_event(
                logoff_time,
                user,
                event_type="Logoff",
                resource="Windows",
                details="User logout from workstation",
            )
        )
        
        # ── Post-process: fill session_duration and command_sequence ──────────
        session_duration_mins = int((logoff_time - logon_time).total_seconds() / 60)
        # Build ordered command sequence from non-logon/logoff activity events
        cmd_seq = "|".join(
            f"{e['resource']}:{e['application']}"
            for e in day_events
            if e['event_type'] not in ("Logon", "Logoff")
        )
        for e in day_events:
            e['session_duration'] = session_duration_mins
            e['command_sequence'] = cmd_seq
        
        return day_events
    
    def generate_all_events(self) -> List[Dict]:
        """
        Generate all events for all users over all days.
        
        Returns:
            List of all generated events
        """
        if not self.user_profiles:
            self.load_user_profiles()
        
        print(f"Generating events for {len(self.user_profiles)} users over {self.num_days} days...")
        
        base_date = datetime(2026, 7, 1)
        self.events = []
        
        for user_idx, user in enumerate(self.user_profiles):
            for day_idx in range(self.num_days):
                day_events = self.generate_daily_events(user, day_idx, base_date)
                self.events.extend(day_events)
            
            if (user_idx + 1) % 20 == 0:
                print(f"  Generated events for {user_idx + 1}/{len(self.user_profiles)} users")
        
        print(f"[OK] Generated {len(self.events)} total events")
        return self.events
    
    def save_to_csv(self) -> None:
        """
        Save events to CSV file.
        """
        if not self.events:
            print("No events to save. Call generate_all_events() first.")
            return
        
        output_path = Path(self.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"Saving events to {self.output_file}...")
        
        # Sort by timestamp
        sorted_events = sorted(self.events, key=lambda x: x['timestamp'])
        
        headers = [
            "timestamp", "date", "day", "session_id", "user_id", "employee_name",
            "role", "department", "manager_id", "assigned_device", "device_type",
            "device_fingerprint", "mac_address", "source_ip", "office_location",
            "event_type", "resource", "application", "process_name", "details",
            "status", "risk_score", "session_duration", "command_sequence",
        ]
        
        with open(self.output_file, mode='w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=headers)
            writer.writeheader()
            writer.writerows(sorted_events)
        
        print(f"[OK] Saved {len(sorted_events)} events to {self.output_file}")
    
    def print_statistics(self) -> None:
        """
        Print statistics about generated events.
        """
        if not self.events:
            print("No events generated.")
            return
        
        print("\n" + "=" * 60)
        print("EVENT GENERATION STATISTICS")
        print("=" * 60)
        
        event_types = {}
        for event in self.events:
            et = event['event_type']
            event_types[et] = event_types.get(et, 0) + 1
        
        print(f"Total Events Generated: {len(self.events)}")
        print(f"Date Range: 2026-07-01 to 2026-07-{self.num_days}")
        print(f"Average Events per User: {len(self.events) / len(self.user_profiles):.1f}")
        
        print("\nEvent Type Distribution:")
        for et in sorted(event_types.keys()):
            count = event_types[et]
            percentage = (count / len(self.events)) * 100
            print(f"  {et:20s}: {count:6d} ({percentage:5.1f}%)")
        
        print("=" * 60 + "\n")


def main():
    """
    Main function to generate and save enterprise events.
    """
    try:
        # Create generator
        generator = EventGenerator(
            user_profiles_file=USER_PROFILES_FILE,
            output_file=EVENTS_FILE,
            num_days=NUM_DAYS,
            random_seed=RANDOM_SEED,
        )
        
        # Generate events
        generator.generate_all_events()
        
        # Save to CSV
        generator.save_to_csv()
        
        # Print statistics
        generator.print_statistics()
        
        print("[OK] Module 2 (Event Generator) completed successfully!")
        
    except Exception as e:
        print(f"[ERROR] Error in Event Generator: {str(e)}")
        raise


if __name__ == "__main__":
    main()
