"""
Constants for CyberGuard AI Project

This module defines all constants used across the project including
role distributions, departments, IP ranges, event types, and file configurations.
"""

from typing import Dict, List, Tuple
from enum import Enum

# ============================================================================
# ROLE DISTRIBUTION AND CONFIGURATION
# ============================================================================

ROLE_DISTRIBUTION: Dict[str, float] = {
    "Employee": 0.70,
    "Developer": 0.15,
    "Admin": 0.05,
    "Service Account": 0.05,
    "Edge Device": 0.05,
}

ROLES: List[str] = list(ROLE_DISTRIBUTION.keys())

# ============================================================================
# DEPARTMENTS
# ============================================================================

DEPARTMENTS: List[str] = [
    "Engineering",
    "HR",
    "Finance",
    "Sales",
    "Security",
    "IT",
]

# ============================================================================
# DEVICE TYPES AND CONFIGURATIONS
# ============================================================================

DEVICE_TYPES: Dict[str, List[str]] = {
    "Employee": ["Laptop", "Desktop", "Mobile"],
    "Developer": ["Laptop", "Desktop", "Workstation"],
    "Admin": ["Laptop", "Desktop", "Server"],
    "Service Account": ["Server", "Container"],
    "Edge Device": ["IoT Device", "Camera", "Sensor"],
}

OPERATING_SYSTEMS: Dict[str, List[str]] = {
    "Laptop": ["Windows 11", "macOS 13", "Ubuntu 22.04"],
    "Desktop": ["Windows 11", "macOS 13", "Ubuntu 22.04"],
    "Mobile": ["iOS 17", "Android 13", "Android 14"],
    "Workstation": ["Ubuntu 22.04", "Windows 11 Pro"],
    "Server": ["Ubuntu 22.04", "CentOS 8", "Red Hat 8"],
    "Container": ["Alpine Linux", "Ubuntu 22.04"],
    "IoT Device": ["Linux Embedded", "RTOS"],
    "Camera": ["Embedded Linux", "Proprietary OS"],
    "Sensor": ["Embedded Linux", "FreeRTOS"],
}

BROWSERS: List[str] = [
    "Chrome",
    "Firefox",
    "Safari",
    "Edge",
    "Opera",
]

AUTHENTICATION_METHODS: List[str] = [
    "Password",
    "MFA",
    "Certificate",
    "OAuth",
    "SSO",
]

# ============================================================================
# OFFICE LOCATIONS AND IP RANGES
# ============================================================================

OFFICE_LOCATIONS: Dict[str, Tuple[str, str, str]] = {
    "New York": ("10.1.0.0", "10.1.255.255", "192.168.1.0"),
    "San Francisco": ("10.2.0.0", "10.2.255.255", "192.168.2.0"),
    "London": ("10.3.0.0", "10.3.255.255", "192.168.3.0"),
    "Tokyo": ("10.4.0.0", "10.4.255.255", "192.168.4.0"),
    "Singapore": ("10.5.0.0", "10.5.255.255", "192.168.5.0"),
}

HOME_IP_RANGES: Dict[str, Tuple[str, int, int]] = {
    "New York": ("203.0.113.", 1, 254),
    "San Francisco": ("198.51.100.", 1, 254),
    "London": ("192.0.2.", 1, 254),
    "Tokyo": ("198.18.", 0, 255),
    "Singapore": ("198.19.", 0, 255),
}

# ============================================================================
# EVENT TYPES AND RESOURCES
# ============================================================================

EVENT_TYPES: List[str] = [
    "Logon",
    "Logoff",
    "HTTP",
    "File",
    "API",
    "USB Connect",
    "USB Disconnect",
    "Print",
    "Email Send",
    "Email Receive",
]

RESOURCES: List[str] = [
    "Git",
    "Jenkins",
    "CRM",
    "Email",
    "HR Portal",
    "Database",
    "Active Directory",
    "File Server",
    "API Gateway",
    "Intranet",
]

# ============================================================================
# ROLE-SPECIFIC RESOURCE ACCESS
# ============================================================================

ROLE_RESOURCE_ACCESS: Dict[str, List[str]] = {
    "Employee": [
        "Email",
        "CRM",
        "HR Portal",
        "Intranet",
        "File Server",
    ],
    "Developer": [
        "Git",
        "Jenkins",
        "API Gateway",
        "Database",
        "File Server",
    ],
    "Admin": [
        "Active Directory",
        "Database",
        "File Server",
        "API Gateway",
        "Email",
    ],
    "Service Account": [
        "API Gateway",
        "Database",
        "Git",
        "File Server",
    ],
    "Edge Device": [
        "API Gateway",
        "Database",
        "File Server",
    ],
}

# ============================================================================
# APPLICATIONS AND PROCESS NAMES
# ============================================================================

APPLICATIONS: Dict[str, List[str]] = {
    "Employee": [
        "Outlook",
        "Chrome",
        "Salesforce",
        "Teams",
        "Slack",
    ],
    "Developer": [
        "Visual Studio Code",
        "Git",
        "Terminal",
        "Docker",
        "Postman",
    ],
    "Admin": [
        "Active Directory",
        "SQL Server",
        "PowerShell",
        "Terminal",
        "Chrome",
    ],
    "Service Account": [
        "Python",
        "Node.js",
        "Docker",
        "Kubernetes",
    ],
    "Edge Device": [
        "Sensor Agent",
        "Data Collector",
        "IoT Gateway",
    ],
}

# ============================================================================
# PROCESS NAMES
# ============================================================================

PROCESS_NAMES: Dict[str, List[str]] = {
    "Employee": [
        "outlook.exe",
        "chrome.exe",
        "teams.exe",
        "explorer.exe",
    ],
    "Developer": [
        "code.exe",
        "git.exe",
        "bash.exe",
        "docker.exe",
        "postman.exe",
    ],
    "Admin": [
        "powershell.exe",
        "sqlservr.exe",
        "svchost.exe",
        "dsa.msc",
    ],
    "Service Account": [
        "python.exe",
        "node.exe",
        "docker.exe",
        "kubelet.exe",
    ],
    "Edge Device": [
        "sensor_agent",
        "data_collector",
        "iot_gateway",
    ],
}

# ============================================================================
# FILE TYPES AND CONFIDENTIALITY LEVELS
# ============================================================================

FILE_TYPES: List[str] = [
    ".docx",
    ".xlsx",
    ".pdf",
    ".pptx",
    ".csv",
    ".json",
    ".sql",
    ".zip",
    ".tar.gz",
]

CONFIDENTIAL_FILES: List[str] = [
    "financial_records",
    "customer_data",
    "source_code",
    "security_audit",
    "executive_summary",
    "strategic_plan",
    "employee_records",
    "api_keys",
    "database_credentials",
    "compliance_report",
]

# ============================================================================
# ATTACK TYPES AND PARAMETERS
# ============================================================================

ATTACK_TYPES: List[str] = [
    "Brute Force",
    "Impossible Travel",
    "Device Spoofing",
    "Data Exfiltration",
    "Privilege Escalation",
    "Credential Stuffing",
    "Low-and-Slow Exfiltration",
    "Insider Drift",
]

# Edge-case label (not a hard attack – used for false-positive tuning)
EDGE_CASE_TYPES: List[str] = ["Insider Drift"]

# Brute Force Attack
BRUTE_FORCE_FAILED_ATTEMPTS: Tuple[int, int] = (15, 20)
BRUTE_FORCE_TIME_WINDOW_MINUTES: Tuple[int, int] = (1, 2)

# Impossible Travel Attack
IMPOSSIBLE_TRAVEL_TIME_WINDOW_MINUTES: Tuple[int, int] = (5, 10)

# Data Exfiltration Attack (bulk – 40-60 files in one session)
DATA_EXFILTRATION_FILE_COUNT: Tuple[int, int] = (40, 60)

# Credential Stuffing Attack
CREDENTIAL_STUFFING_TARGETS: Tuple[int, int] = (5, 10)   # distinct user_ids attempted
CREDENTIAL_STUFFING_FAILURE_RATE: float = 0.85            # 85% failure rate
CREDENTIAL_STUFFING_TIME_WINDOW_MINUTES: int = 10

# Low-and-Slow Exfiltration Attack (2-4 files/day over 15-20 days, off-hours)
LOW_SLOW_FILES_PER_DAY: Tuple[int, int] = (2, 4)
LOW_SLOW_DURATION_DAYS: Tuple[int, int] = (15, 20)
LOW_SLOW_HOUR_RANGE: Tuple[int, int] = (23, 4)   # 11pm – 4am

# Insider Drift (edge case – 1-2 new resources/week over 3-4 weeks)
INSIDER_DRIFT_RESOURCES_PER_WEEK: Tuple[int, int] = (1, 2)
INSIDER_DRIFT_WEEKS: Tuple[int, int] = (3, 4)

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

NUM_USERS: int = 100
NUM_DAYS: int = 30
EVENTS_PER_USER_PER_DAY: Tuple[int, int] = (10, 25)

# Percentage of users to inject attacks for
ATTACK_INJECTION_PERCENTAGE: float = 0.20  # 20% of users

# ============================================================================
# DATA FILE PATHS
# ============================================================================

DATA_DIR: str = "data/synthetic"
USER_PROFILES_FILE: str = "data/synthetic/user_profiles.csv"
EVENTS_FILE: str = "data/synthetic/events.csv"
EVENTS_WITH_ATTACKS_FILE: str = "data/synthetic/events_with_attacks.csv"
FEATURES_FILE: str = "data/synthetic/features.csv"
ISOLATION_FOREST_PREDICTIONS_FILE: str = "data/synthetic/isolation_forest_predictions.csv"
XGBOOST_PREDICTIONS_FILE: str = "data/synthetic/xgboost_predictions.csv"
LSTM_PREDICTIONS_FILE: str = "data/synthetic/lstm_predictions.csv"
COLD_START_SCORES_FILE: str = "data/synthetic/cold_start_scores.csv"
SHAP_EXPLANATIONS_FILE: str = "data/synthetic/shap_explanations.csv"

# ============================================================================
# MODEL HYPERPARAMETERS
# ============================================================================

# Isolation Forest
IF_CONTAMINATION: float = 0.1  # Expected proportion of anomalies
IF_N_ESTIMATORS: int = 100
IF_RANDOM_STATE: int = 42

# XGBoost
XGBOOST_N_ESTIMATORS: int = 100
XGBOOST_MAX_DEPTH: int = 6
XGBOOST_LEARNING_RATE: float = 0.1
XGBOOST_RANDOM_STATE: int = 42

# ============================================================================
# VISUALIZATION COLORS
# ============================================================================

COLOR_PALETTE: Dict[str, str] = {
    "normal": "#2ecc71",
    "anomaly": "#e74c3c",
    "brute_force": "#c0392b",
    "impossible_travel": "#e67e22",
    "device_spoofing": "#f39c12",
    "data_exfiltration": "#9b59b6",
    "privilege_escalation": "#e74c3c",
    "credential_stuffing": "#1abc9c",
    "low_and_slow_exfiltration": "#3498db",
    "insider_drift": "#95a5a6",
}

# ============================================================================
# LOGGING AND DEBUGGING
# ============================================================================

RANDOM_SEED: int = 42