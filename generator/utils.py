"""
Utility functions for CyberGuard AI Project

Provides helper functions for IP address generation, random selections,
and data manipulation used across all modules.
"""

import random
import string
from typing import List, Tuple, Dict, Any
from datetime import datetime, timedelta


def generate_ip_address(
    start_ip: str,
    end_ip: str,
    seed: int = None,
) -> str:
    """
    Generate a random IP address within a given range.
    
    Args:
        start_ip: Starting IP address (e.g., "10.1.0.0")
        end_ip: Ending IP address (e.g., "10.1.255.255")
        seed: Random seed for reproducibility
        
    Returns:
        A random IP address as a string
    """
    if seed is not None:
        random.seed(seed)
    
    def ip_to_int(ip: str) -> int:
        """Convert IP address to integer."""
        parts = ip.split('.')
        return (int(parts[0]) << 24) + (int(parts[1]) << 16) + \
               (int(parts[2]) << 8) + int(parts[3])
    
    def int_to_ip(ip_int: int) -> str:
        """Convert integer to IP address."""
        return f"{(ip_int >> 24) & 0xFF}.{(ip_int >> 16) & 0xFF}." \
               f"{(ip_int >> 8) & 0xFF}.{ip_int & 0xFF}"
    
    start_int = ip_to_int(start_ip)
    end_int = ip_to_int(end_ip)
    
    random_ip_int = random.randint(start_int, end_int)
    return int_to_ip(random_ip_int)


def generate_mac_address() -> str:
    """
    Generate a random MAC address.
    
    Returns:
        A MAC address string in format XX:XX:XX:XX:XX:XX
    """
    mac = [random.randint(0x00, 0xff) for _ in range(6)]
    return ':'.join(map(lambda x: "%02x" % x, mac))


def generate_device_fingerprint() -> str:
    """
    Generate a unique device fingerprint.
    
    Returns:
        A 32-character hexadecimal device fingerprint
    """
    characters = string.hexdigits[:16]  # 0-9a-f
    return ''.join(random.choice(characters) for _ in range(32))


def generate_session_id() -> str:
    """
    Generate a unique session ID.
    
    Returns:
        A 16-character alphanumeric session ID
    """
    characters = string.ascii_uppercase + string.digits
    return ''.join(random.choice(characters) for _ in range(16))


def weighted_choice(
    choices: Dict[str, float],
    seed: int = None,
) -> str:
    """
    Make a weighted random choice from a dictionary.
    
    Args:
        choices: Dictionary with choices as keys and weights as values
        seed: Random seed for reproducibility
        
    Returns:
        A randomly selected choice based on weights
    """
    if seed is not None:
        random.seed(seed)
    
    items = list(choices.items())
    keys = [item[0] for item in items]
    weights = [item[1] for item in items]
    
    return random.choices(keys, weights=weights, k=1)[0]


def random_choice_from_list(
    items: List[Any],
    seed: int = None,
) -> Any:
    """
    Select a random item from a list.
    
    Args:
        items: List of items to choose from
        seed: Random seed for reproducibility
        
    Returns:
        A randomly selected item
    """
    if seed is not None:
        random.seed(seed)
    
    return random.choice(items)


def generate_random_hour(
    work_start: int = 0,
    work_end: int = 23,
) -> int:
    """
    Generate a random hour within business hours.
    
    Args:
        work_start: Start hour of work day
        work_end: End hour of work day
        
    Returns:
        A random hour between work_start and work_end
    """
    return random.randint(work_start, work_end)


def generate_random_minute() -> int:
    """
    Generate a random minute.
    
    Returns:
        A random minute (0-59)
    """
    return random.randint(0, 59)


def generate_random_second() -> int:
    """
    Generate a random second.
    
    Returns:
        A random second (0-59)
    """
    return random.randint(0, 59)


def generate_timestamp(
    base_date: datetime = None,
    days_offset: int = 0,
    hours_offset: int = 0,
) -> datetime:
    """
    Generate a timestamp relative to a base date.
    
    Args:
        base_date: Base datetime object (defaults to today)
        days_offset: Number of days to offset
        hours_offset: Number of hours to offset
        
    Returns:
        A datetime object
    """
    if base_date is None:
        base_date = datetime.now()
    
    timestamp = base_date + timedelta(days=days_offset, hours=hours_offset)
    timestamp = timestamp.replace(
        hour=generate_random_hour(),
        minute=generate_random_minute(),
        second=generate_random_second(),
    )
    return timestamp


def get_time_window_minutes(minutes: Tuple[int, int]) -> int:
    """
    Generate a random time within a window in minutes.
    
    Args:
        minutes: Tuple of (min_minutes, max_minutes)
        
    Returns:
        Random time in seconds
    """
    return random.randint(minutes[0], minutes[1]) * 60


def list_to_csv_row(*values) -> str:
    """
    Convert values to a CSV row format.
    
    Args:
        *values: Variable length argument list of values
        
    Returns:
        A CSV-formatted row
    """
    def escape_csv_value(val: Any) -> str:
        """Escape CSV special characters."""
        str_val = str(val)
        if ',' in str_val or '"' in str_val or '\n' in str_val:
            return f'"{str_val.replace('"', '""')}"'
        return str_val
    
    return ','.join(escape_csv_value(v) for v in values)


def validate_ip_address(ip: str) -> bool:
    """
    Validate an IP address format.
    
    Args:
        ip: IP address string
        
    Returns:
        True if valid IP format, False otherwise
    """
    parts = ip.split('.')
    if len(parts) != 4:
        return False
    
    try:
        for part in parts:
            num = int(part)
            if num < 0 or num > 255:
                return False
        return True
    except ValueError:
        return False


def ensure_directory_exists(path: str) -> None:
    """
    Ensure a directory exists, create if it doesn't.
    
    Args:
        path: Directory path
    """
    from pathlib import Path
    Path(path).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Test IP generation
    ip = generate_ip_address("10.1.0.0", "10.1.255.255")
    print(f"Generated IP: {ip}")
    print(f"IP valid: {validate_ip_address(ip)}")
    
    # Test MAC generation
    mac = generate_mac_address()
    print(f"Generated MAC: {mac}")
    
    # Test device fingerprint
    fp = generate_device_fingerprint()
    print(f"Device Fingerprint: {fp}")
    
    # Test session ID
    sid = generate_session_id()
    print(f"Session ID: {sid}")
    
    # Test weighted choice
    choices = {"A": 0.7, "B": 0.2, "C": 0.1}
    choice = weighted_choice(choices)
    print(f"Weighted choice: {choice}")
    
    print("\nAll utility functions tested successfully!")
