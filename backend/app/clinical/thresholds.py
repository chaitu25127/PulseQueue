"""Versioned clinical-rule constants for PulseQueue.

PROTOTYPE CONFIGURATION — not clinically validated. Thresholds are summarised from
public guidance (NEWS2 / RCP 2017, qSOFA / Sepsis-3) plus explicit safety floors
chosen for this research prototype. Every change must bump RULES_VERSION.
"""
from __future__ import annotations

RULES_VERSION = "clinical-rules-1.0.0"

# ---------------------------------------------------------------------------
# 5-level attention priority scale (1 = most urgent). Non-diagnostic wording.
# Queue targets are prototype display hints, NOT clinical SLAs.
# ---------------------------------------------------------------------------
URGENCY = {
    1: {"key": "immediate", "label": "Immediate", "short": "P1", "hint": "See now", "color": "red"},
    2: {"key": "emergent", "label": "Emergent", "short": "P2", "hint": "See within minutes", "color": "orange"},
    3: {"key": "urgent", "label": "Urgent", "short": "P3", "hint": "See within 15-30 min", "color": "amber"},
    4: {"key": "standard", "label": "Standard", "short": "P4", "hint": "See within 1 hour", "color": "blue"},
    5: {"key": "low", "label": "Low priority", "short": "P5", "hint": "When capacity allows", "color": "green"},
}

# ---------------------------------------------------------------------------
# Intake validation ranges (adults only in this prototype)
# ---------------------------------------------------------------------------
AGE_RANGE = (18, 120)
VITAL_RANGES = {
    "hr": (20.0, 300.0),        # bpm
    "rr": (4.0, 70.0),          # breaths / min
    "spo2": (50.0, 100.0),      # %
    "sbp": (40.0, 300.0),       # mmHg
    "dbp": (20.0, 200.0),       # mmHg
    "temp_c": (30.0, 45.0),     # Celsius
}
VITAL_LABELS = {
    "hr": "Heart rate",
    "rr": "Respiratory rate",
    "spo2": "SpO2",
    "sbp": "Systolic BP",
    "dbp": "Diastolic BP",
    "temp_c": "Temperature",
    "consciousness": "Consciousness",
    "on_oxygen": "On oxygen",
}
VITAL_UNITS = {
    "hr": "bpm", "rr": "/min", "spo2": "%", "sbp": "mmHg", "dbp": "mmHg", "temp_c": "°C",
}
SEXES = ["male", "female", "other"]
CONSCIOUSNESS = ["alert", "voice", "pain", "unresponsive"]
CONSCIOUSNESS_ORD = {"alert": 0, "voice": 1, "pain": 2, "unresponsive": 3}

# Core vitals used by the missing-data safety floor
CORE_VITALS = ["hr", "rr", "spo2", "sbp", "consciousness"]
ALL_VITALS = ["hr", "rr", "spo2", "sbp", "dbp", "temp_c", "consciousness", "on_oxygen"]

# ---------------------------------------------------------------------------
# NEWS2 (summarised from Royal College of Physicians NEWS2, 2017)
# ---------------------------------------------------------------------------
NEWS2_HIGH_THRESHOLD = 7      # >=7: high risk band
NEWS2_CRITICAL_THRESHOLD = 9  # >=9: prototype critical floor
NEWS2_MEDIUM_THRESHOLD = 5    # 5-6: medium risk band

# ---------------------------------------------------------------------------
# Deterministic safety floors: floor level = most urgent priority the machine
# is allowed to give when the trigger is present (1 = Immediate, 5 = Low).
# A floor can only RAISE priority (lower the number), never lower it.
# ---------------------------------------------------------------------------
FLOOR_LEVELS = {
    "red_flag_single": 2,
    "red_flag_multiple": 1,
    "red_flag_plus_critical_vital": 1,
    "critical_vital": 2,              # overridden by most severe critical vital level
    "critical_vital_extreme": 1,
    "multiple_critical_vitals": 1,
    "news2_high": 2,
    "news2_critical": 1,
    "qsofa_positive": 2,
    "missing_core_vitals": 3,         # >=3 of 5 core vitals missing -> at least Urgent
    "missing_key_vital": 4,           # SpO2 or RR missing -> cannot be Low priority
}

CRITICAL_VITAL = {
    "spo2_low": 91.0, "spo2_extreme_low": 88.0,
    "rr_high": 25.0, "rr_extreme_high": 30.0,
    "sbp_low": 90.0, "sbp_extreme_low": 80.0,
    "hr_low": 40.0, "hr_high": 131.0,
    "hr_extreme_low": 35.0, "hr_extreme_high": 160.0,
    "temp_low": 35.0, "temp_high": 40.0,
    "temp_extreme_low": 34.0, "temp_extreme_high": 41.0,
}
CRITICAL_CONSCIOUSNESS = ["voice", "pain", "unresponsive"]
EXTREME_CONSCIOUSNESS = ["pain", "unresponsive"]
MISSING_CORE_COUNT_FLOOR = 3

# ---------------------------------------------------------------------------
# Trend / deterioration triggers between consecutive readings
# ---------------------------------------------------------------------------
TREND = {
    "spo2_drop": 3.0,          # percentage points
    "rr_rise": 4.0,            # /min
    "sbp_drop": 20.0,          # mmHg
    "hr_rise": 20.0,           # bpm
    "temp_rise": 1.5,          # °C
    "news2_rise": 2,           # points
    "escalation_steps": 1,     # escalate at least 1 priority level above previous machine level
}

# ---------------------------------------------------------------------------
# Complaint taxonomy shared by Gemini extraction, local NLP, ML and KG
# ---------------------------------------------------------------------------
COMPLAINT_CATEGORIES = [
    "chest_pain",
    "breathlessness",
    "bleeding",
    "altered_consciousness",
    "stroke_symptoms",
    "severe_abdominal_pain",
    "trauma_injury",
    "fever_infection",
    "vomiting_diarrhoea",
    "weakness_dizziness",
    "minor_complaint",
    "other",
]

RED_FLAGS = [
    "chest_pain",
    "severe_breathlessness",
    "active_bleeding",
    "altered_mentality",
    "stroke_signs",
    "severe_abdominal_pain",
    "major_trauma",
    "shock_signs",
]

HISTORY_FLAGS = [
    "diabetes",
    "hypertension",
    "heart_disease",
    "copd_or_asthma",
    "kidney_disease",
    "immunocompromised",
    "pregnancy",
    "bleeding_disorder",
    "smoker",
]

HUMAN_LABELS = {
    # categories
    "chest_pain": "chest pain",
    "breathlessness": "breathlessness",
    "bleeding": "bleeding",
    "altered_consciousness": "altered consciousness",
    "stroke_symptoms": "stroke-like symptoms",
    "severe_abdominal_pain": "severe abdominal pain",
    "trauma_injury": "trauma / injury",
    "fever_infection": "fever / infection signs",
    "vomiting_diarrhoea": "vomiting / diarrhoea",
    "weakness_dizziness": "weakness / dizziness",
    "minor_complaint": "minor complaint",
    "other": "other complaint",
    # red flags
    "severe_breathlessness": "severe breathlessness",
    "active_bleeding": "active bleeding",
    "altered_mentality": "altered mentality",
    "stroke_signs": "stroke-like signs",
    "severe_abdominal_pain": "severe abdominal pain",
    "major_trauma": "major trauma",
    "shock_signs": "signs of shock",
    # history
    "diabetes": "diabetes",
    "hypertension": "high blood pressure",
    "heart_disease": "heart disease",
    "copd_or_asthma": "COPD / asthma",
    "kidney_disease": "kidney disease",
    "immunocompromised": "weakened immunity",
    "pregnancy": "pregnancy",
    "bleeding_disorder": "bleeding disorder",
    "smoker": "smoker",
    "voice": "responds to voice",
    "pain": "responds to pain",
    "unresponsive": "unresponsive",
}
