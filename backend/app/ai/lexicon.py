"""English complaint lexicon.

Hand-authored synthetic data for a prototype. Used by:
- local char-n-gram complaint classifier training (`ml_training/train_complaint_nlp.py`)
- local red-flag keyword extraction (`backend/app/ai/complaint_nlp.py`)
- synthetic intake/demo fixtures

Nothing here is clinical guidance or a diagnosis. Negation handling is deliberately simple.
"""
from __future__ import annotations

LEXICON_VERSION = "lexicon-1.0.0"

# Language group -> language code (English is the only supported language)
LANG_GROUPS = ["en"]
LANG_GROUP_TO_LANG = {"en": "en"}

PREFIXES = {
    "en": ["doctor, ", "sir, ", "please check, ", "my ", ""],
}
SUFFIXES = {
    "en": ["", " since morning", " since two hours", " since last night", " for two days"],
}

CATEGORY_PHRASES: dict[str, dict[str, list[str]]] = {
    "chest_pain": {
        "en": ["chest pain", "heavy pressure in chest", "chest tightness and sweating", "pain in chest spreading to left arm"],
    },
    "breathlessness": {
        "en": ["breathlessness", "shortness of breath", "cannot breathe properly", "breathing fast and hard"],
    },
    "bleeding": {
        "en": ["heavy bleeding", "vomiting blood", "blood in stool", "bleeding from wound", "nose bleeding"],
    },
    "altered_consciousness": {
        "en": ["unconscious", "fainted suddenly", "confused and drowsy", "having a seizure", "not responding to calls"],
    },
    "stroke_symptoms": {
        "en": ["face drooping on one side", "weakness on one side", "slurred speech", "cannot move right arm", "sudden vision loss"],
    },
    "severe_abdominal_pain": {
        "en": ["severe stomach pain", "severe abdominal pain", "worst stomach pain of my life", "hard belly with pain"],
    },
    "trauma_injury": {
        "en": ["road accident", "fell from bike", "head injury after fall", "deep cut on leg", "suspected fracture", "hit by vehicle"],
    },
    "fever_infection": {
        "en": ["high fever with chills", "fever since yesterday", "burning urine and fever", "fever with body ache"],
    },
    "vomiting_diarrhoea": {
        "en": ["vomiting since morning", "loose motions", "watery diarrhoea", "throwing up repeatedly"],
    },
    "weakness_dizziness": {
        "en": ["feeling weak", "dizzy and lightheaded", "general weakness", "giddiness when standing"],
    },
    "minor_complaint": {
        "en": ["small cut on finger", "mild cold and cough", "slight headache", "minor bruise", "routine checkup", "slight body pain"],
    },
    "other": {
        "en": ["not feeling well", "skin rash", "ear pain", "tooth pain", "back pain"],
    },
}

# Red-flag keyword phrases (lowercase substring match on normalized text)
RED_FLAG_KEYWORDS: dict[str, list[str]] = {
    "chest_pain": [
        "chest pain", "chest tightness", "chest pressure", "pressure in chest", "chest heaviness",
        "pain in chest",
    ],
    "severe_breathlessness": [
        "breathless", "cannot breathe", "can't breathe", "cant breathe", "not able to breathe",
        "difficulty breathing", "shortness of breath", "severe difficulty breathing",
    ],
    "active_bleeding": [
        "bleeding", "vomiting blood", "blood vomiting", "blood in stool", "blood in vomit",
    ],
    "altered_mentality": [
        "unconscious", "fainted", "fainting", "not responding", "seizure", "convulsions",
        "confused and drowsy", "not making sense",
    ],
    "stroke_signs": [
        "face droop", "face weakness", "slurred speech", "cannot move right arm", "cannot move left arm",
        "one side weakness", "weakness on one side", "numbness on one side", "sudden vision loss",
    ],
    "severe_abdominal_pain": [
        "severe stomach pain", "severe abdominal pain", "severe abdomen pain", "worst stomach pain",
    ],
    "major_trauma": [
        "road accident", "fell from bike", "head injury", "deep cut", "deep wound", "fracture",
        "hit by vehicle",
    ],
    "shock_signs": [
        "cold and clammy", "cold sweat", "clammy", "very pale", "pale and sweaty", "low blood pressure",
        "cold sweat and dizzy",
    ],
}

NEGATION_PREFIXES = ["no ", "not ", "without ", "denies ", "no history of "]
NEGATION_SUFFIXES: list[str] = []


def normalize_text(text: str) -> str:
    """Lowercase + collapse whitespace."""
    return " ".join(str(text or "").lower().split())
