# utilities.py — Shared helper functions for TicketGenie pipeline

import pandas as pd
import re
import numpy as np


def load_data(file_name, sheet_name=0):
    """Loads data from an Excel file and returns a DataFrame."""
    try:
        df = pd.read_excel(file_name, sheet_name=sheet_name)
        return df
    except FileNotFoundError:
        print(f"[ERROR] File not found: '{file_name}'")
        return pd.DataFrame()
    except Exception as e:
        print(f"[ERROR] Failed to load '{file_name}': {e}")
        return pd.DataFrame()


def preprocess_text(text):
    """Cleans and normalizes raw ticket text for ML consumption."""
    if pd.isna(text) or text is None:
        return ""
    text = str(text).lower().strip()
    # Remove email-style prefixes (Fwd:, Re:, SR-XXXX //)
    text = re.sub(r'^(fwd:|re:|sr-\d+\s*//\s*)', '', text, flags=re.IGNORECASE).strip()
    # Remove punctuation but keep alphanumerics and spaces
    text = re.sub(r'[^\w\s]', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def anonymize_customers(df, customer_col='Customer'):
    """Replaces real customer names with anonymous IDs to protect PII."""
    if customer_col not in df.columns:
        print(f"[WARN] Column '{customer_col}' not found — skipping anonymization.")
        return df

    cleaned = df[customer_col].fillna('UNKNOWN').astype(str).str.strip().str.upper()
    unique_names = cleaned.unique()
    anon_map = {name: f'ANON_{i+1:04d}' for i, name in enumerate(unique_names)}
    df['Anonymous_Customer_ID'] = cleaned.map(anon_map)
    df.drop(columns=[customer_col], inplace=True, errors='ignore')
    return df


# ---------------------------------------------------------------------------
# Priority assignment — keyword-based heuristic
# ---------------------------------------------------------------------------
_URGENT_KEYWORDS = [
    "down", "critical", "halt", "emergency", "cannot access",
    "system down", "production stop", "server crash", "data loss",
    "security breach", "blocker",
]
_HIGH_KEYWORDS = [
    "error", "fail", "missing", "delay", "incorrect", "wrong",
    "not working", "mismatch", "stuck", "unable", "broken",
    "crash", "timeout", "rejected",
]
_LOW_KEYWORDS = [
    "enhancement", "cosmetic", "minor", "typo", "suggestion",
    "nice to have", "future", "improvement", "formatting",
]


def determine_priority(text):
    """Assigns Urgent / High / Medium / Low priority based on keywords."""
    text = str(text).lower()
    if any(kw in text for kw in _URGENT_KEYWORDS):
        return "Urgent"
    if any(kw in text for kw in _HIGH_KEYWORDS):
        return "High"
    if any(kw in text for kw in _LOW_KEYWORDS):
        return "Low"
    return "Medium"


# ---------------------------------------------------------------------------
# Routing map — maps module → suggested team / queue
# ---------------------------------------------------------------------------
ROUTING_MAP = {
    "PO":             "Procurement Team",
    "Purchase Order": "Procurement Team",
    "QC":             "Quality Control Team",
    "Invy":           "Inventory / Stores Team",
    "Payroll":        "HR & Payroll Team",
    "Paper DSales":   "Paper Domestic Sales Team",
    "FA":             "Finance & Accounts Team",
    "Web Approval":   "IT Web Services Team",
    "RMI":            "Raw Material Inspection Team",
    "Domestic Sales": "Domestic Sales Team",
    "MIS":            "MIS & Reporting Team",
    "SPG":            "SPG Operations Team",
    "MMS":            "Maintenance Management Team",
    "User Rights":    "IT Security / Access Control Team",
    "Wvg Sales":      "Weaving Sales Team",
    "Einvoice":       "E-Invoice / GST Compliance Team",
    "E-Invoice":      "E-Invoice / GST Compliance Team",
    "Scrap Sales":    "Scrap & Waste Sales Team",
    "HT Sales":       "HT Sales Team",
    "PPC":            "Production Planning Team",
    "Automail":       "IT Automation Team",
    "LSales":         "L-Sales Team",
    "Waste Sales":    "Scrap & Waste Sales Team",
    "WSales":         "W-Sales Team",
    "Power":          "Power / Utilities Team",
    "Pre SPG":        "Pre-SPG Operations Team",
    "Post SPG":       "Post-SPG Operations Team",
    "Fabric Sales":   "Fabric Sales Team",
    "General":        "General Support Team",
    "Prodn":          "Production Team",
    "Canteen":        "Admin / Facilities Team",
    "Depot Sales":    "Depot Sales Team",
    "KN Sales":       "KN Sales Team",
    "Wvg Prep":       "Weaving Preparation Team",
    "Wvg prodn":      "Weaving Production Team",
    "WVG Yinvy":      "Weaving Yarn Inventory Team",
    "All":            "Cross-Functional Support Team",
}


def suggest_routing(module_label):
    """Returns the suggested team for a given module label."""
    return ROUTING_MAP.get(module_label, "General Support Queue — Manual Review Required")
