"""
Module 1: User Profile Generator

Generates realistic enterprise employee profiles with role-based attributes,
device information, and location-based IP assignments.

Generates 100 users with weighted role distribution:
- Employee: 70%
- Developer: 15%
- Admin: 5%
- Service Account: 5%
- Edge Device: 5%

Output: data/synthetic/user_profiles.csv
"""

import csv
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

from constants import (
    ROLE_DISTRIBUTION,
    DEPARTMENTS,
    DEVICE_TYPES,
    OPERATING_SYSTEMS,
    BROWSERS,
    AUTHENTICATION_METHODS,
    OFFICE_LOCATIONS,
    HOME_IP_RANGES,
    NUM_USERS,
    USER_PROFILES_FILE,
    RANDOM_SEED,
)
from utils import (
    generate_ip_address,
    generate_mac_address,
    generate_device_fingerprint,
    weighted_choice,
    random_choice_from_list,
    validate_ip_address,
)


class UserProfileGenerator:
    """
    Generates realistic enterprise user profiles with device and location information.
    
    Attributes:
        num_users: Number of users to generate
        output_file: Path to output CSV file
        random_seed: Seed for reproducibility
    """
    
    def __init__(
        self,
        num_users: int = NUM_USERS,
        output_file: str = USER_PROFILES_FILE,
        random_seed: int = RANDOM_SEED,
    ):
        """
        Initialize the User Profile Generator.
        
        Args:
            num_users: Number of user profiles to generate
            output_file: Path to output CSV file
            random_seed: Seed for reproducibility
        """
        self.num_users = num_users
        self.output_file = output_file
        self.random_seed = random_seed
        random.seed(self.random_seed)
        
        self.user_profiles: List[Dict] = []
        self.user_id_counter = 1000
    
    def generate_user_id(self) -> str:
        """
        Generate a unique user ID.
        
        Returns:
            User ID in format USR-XXXX
        """
        user_id = f"USR-{self.user_id_counter:05d}"
        self.user_id_counter += 1
        return user_id
    
    def generate_employee_name(self) -> str:
        """
        Generate a realistic employee name.
        
        Returns:
            A full name string
        """
        first_names = [
            "Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace",
            "Henry", "Iris", "Jack", "Karen", "Liam", "Maria", "Nathan",
            "Olivia", "Paul", "Quinn", "Rachel", "Samuel", "Teresa",
            "Uma", "Victor", "Wendy", "Xavier", "Yara", "Zoe",
        ]
        last_names = [
            "Anderson", "Baker", "Chen", "Davis", "Evans", "Foster",
            "Garcia", "Harris", "Ito", "Johnson", "Khan", "Lee", "Martinez",
            "Nelson", "O'Brien", "Patel", "Quinn", "Rodriguez", "Smith",
            "Thompson", "Uddin", "Vega", "Wang", "Xavier", "Young", "Zhang",
        ]
        
        return f"{random.choice(first_names)} {random.choice(last_names)}"
    
    def get_role(self) -> str:
        """
        Select a role based on weighted distribution.
        
        Returns:
            A role name
        """
        return weighted_choice(ROLE_DISTRIBUTION)
    
    def get_department(self, role: str) -> str:
        """
        Assign department based on role.
        
        Args:
            role: User role
            
        Returns:
            Department name
        """
        if role == "Service Account":
            return "IT"
        elif role == "Edge Device":
            return "Operations"
        elif role == "Admin":
            return "IT" if random.random() > 0.3 else random.choice(DEPARTMENTS)
        else:
            return random.choice(DEPARTMENTS)
    
    def get_manager_id(self) -> str:
        """
        Assign a manager ID (senior user or None for top-level).
        
        Returns:
            Manager user ID or None
        """
        if random.random() > 0.15:  # 85% have managers
            return f"USR-{random.randint(1000, 1099):05d}"
        return None
    
    def get_device_info(self, role: str) -> Tuple[str, str, str, str]:
        """
        Generate device information based on role.
        
        Args:
            role: User role
            
        Returns:
            Tuple of (device_name, device_type, os, browser)
        """
        device_types = DEVICE_TYPES.get(role, ["Laptop"])
        device_type = random.choice(device_types)
        
        os_options = OPERATING_SYSTEMS.get(device_type, ["Windows 11"])
        operating_system = random.choice(os_options)
        
        browser = random.choice(BROWSERS)
        
        device_name = f"{role.upper()}-DEV-{random.randint(1000, 9999)}"
        
        return device_name, device_type, operating_system, browser
    
    def get_work_hours(self, role: str) -> Tuple[int, int]:
        """
        Get typical work hours based on role.
        
        Args:
            role: User role
            
        Returns:
            Tuple of (work_start_hour, work_end_hour)
        """
        work_hours = {
            "Employee": (9, 18),
            "Developer": (10, 19),
            "Admin": (8, 20),
            "Service Account": (0, 23),
            "Edge Device": (0, 23),
        }
        return work_hours.get(role, (9, 18))
    
    def get_location_ip_info(self) -> Tuple[str, str, str, str]:
        """
        Generate location and IP information.
        
        Returns:
            Tuple of (location, office_ip, home_ip, subnet)
        """
        location = random.choice(list(OFFICE_LOCATIONS.keys()))
        office_start, office_end, subnet = OFFICE_LOCATIONS[location]
        
        office_ip = generate_ip_address(office_start, office_end)
        
        # Generate home IP
        home_prefix, start_range, end_range = HOME_IP_RANGES[location]
        home_suffix = random.randint(start_range, end_range)
        home_ip = f"{home_prefix}{home_suffix}"
        
        return location, office_ip, home_ip, subnet
    
    def generate_profile(self) -> Dict:
        """
        Generate a single user profile.
        
        Returns:
            Dictionary containing user profile information
        """
        user_id = self.generate_user_id()
        role = self.get_role()
        department = self.get_department(role)
        
        device_name, device_type, os, browser = self.get_device_info(role)
        work_start, work_end = self.get_work_hours(role)
        location, office_ip, home_ip, subnet = self.get_location_ip_info()
        
        profile = {
            "user_id": user_id,
            "employee_name": self.generate_employee_name(),
            "role": role,
            "department": department,
            "manager_id": self.get_manager_id(),
            "assigned_device": device_name,
            "device_type": device_type,
            "device_status": "Active",
            "device_fingerprint": generate_device_fingerprint(),
            "mac_address": generate_mac_address(),
            "operating_system": os,
            "browser": browser,
            "authentication_method": random.choice(AUTHENTICATION_METHODS),
            "work_start": work_start,
            "work_end": work_end,
            "office_location": location,
            "office_ip": office_ip,
            "home_ip": home_ip,
            "subnet": subnet,
        }
        
        return profile
    
    def generate_all_profiles(self) -> List[Dict]:
        """
        Generate all user profiles.
        
        Returns:
            List of user profile dictionaries
        """
        print(f"Generating {self.num_users} user profiles...")
        
        self.user_profiles = []
        for i in range(self.num_users):
            profile = self.generate_profile()
            self.user_profiles.append(profile)
            
            if (i + 1) % 20 == 0:
                print(f"  Generated {i + 1}/{self.num_users} profiles")
        
        print(f"[OK] Generated {self.num_users} user profiles")
        return self.user_profiles
    
    def save_to_csv(self) -> None:
        """
        Save user profiles to CSV file.
        """
        if not self.user_profiles:
            print("No profiles to save. Call generate_all_profiles() first.")
            return
        
        # Create output directory if it doesn't exist
        output_path = Path(self.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Define CSV headers
        headers = [
            "user_id",
            "employee_name",
            "role",
            "department",
            "manager_id",
            "assigned_device",
            "device_type",
            "device_status",
            "device_fingerprint",
            "mac_address",
            "operating_system",
            "browser",
            "authentication_method",
            "work_start",
            "work_end",
            "office_location",
            "office_ip",
            "home_ip",
            "subnet",
        ]
        
        print(f"Saving user profiles to {self.output_file}...")
        
        with open(self.output_file, mode='w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=headers)
            writer.writeheader()
            writer.writerows(self.user_profiles)
        
        print(f"[OK] Saved {len(self.user_profiles)} profiles to {self.output_file}")
    
    def get_statistics(self) -> Dict[str, int]:
        """
        Get statistics about generated profiles.
        
        Returns:
            Dictionary with role distribution statistics
        """
        stats = {role: 0 for role in ROLE_DISTRIBUTION.keys()}
        
        for profile in self.user_profiles:
            role = profile["role"]
            stats[role] += 1
        
        return stats
    
    def print_statistics(self) -> None:
        """
        Print statistics about generated profiles.
        """
        if not self.user_profiles:
            print("No profiles generated.")
            return
        
        print("\n" + "=" * 60)
        print("USER PROFILE GENERATION STATISTICS")
        print("=" * 60)
        
        stats = self.get_statistics()
        
        print(f"Total Users Generated: {len(self.user_profiles)}")
        print("\nRole Distribution:")
        for role, count in stats.items():
            percentage = (count / len(self.user_profiles)) * 100
            expected_percentage = ROLE_DISTRIBUTION[role] * 100
            print(f"  {role:20s}: {count:3d} ({percentage:5.1f}%) [Expected: {expected_percentage:5.1f}%]")
        
        print(f"\nDepartments: {len(set(p['department'] for p in self.user_profiles))} unique")
        print(f"Locations: {len(set(p['office_location'] for p in self.user_profiles))} unique")
        print(f"Device Types: {len(set(p['device_type'] for p in self.user_profiles))} unique")
        print("=" * 60 + "\n")


def main():
    """
    Main function to generate and save user profiles.
    """
    try:
        # Create generator
        generator = UserProfileGenerator(
            num_users=NUM_USERS,
            output_file=USER_PROFILES_FILE,
            random_seed=RANDOM_SEED,
        )
        
        # Generate profiles
        generator.generate_all_profiles()
        
        # Save to CSV
        generator.save_to_csv()
        
        # Print statistics
        generator.print_statistics()
        
        print("[OK] Module 1 (User Profile Generator) completed successfully!")
        
    except Exception as e:
        print(f"[ERROR] Error in User Profile Generator: {str(e)}")
        raise


if __name__ == "__main__":
    main()
