"""Pydantic contracts shared by API, pipeline and Gemini structured outputs."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

Sex = Literal["male", "female", "other"]
Consciousness = Literal["alert", "voice", "pain", "unresponsive"]
ComplaintLang = Literal["auto", "en"]
Onset = Literal["minutes", "hours", "days", "unknown"]

ComplaintCategory = Literal[
    "chest_pain", "breathlessness", "bleeding", "altered_consciousness",
    "stroke_symptoms", "severe_abdominal_pain", "trauma_injury", "fever_infection",
    "vomiting_diarrhoea", "weakness_dizziness", "minor_complaint", "other",
]
RedFlag = Literal[
    "chest_pain", "severe_breathlessness", "active_bleeding", "altered_mentality",
    "stroke_signs", "severe_abdominal_pain", "major_trauma", "shock_signs",
]
HistoryFlag = Literal[
    "diabetes", "hypertension", "heart_disease", "copd_or_asthma", "kidney_disease",
    "immunocompromised", "pregnancy", "bleeding_disorder", "smoker",
]


def _blank(v: Any) -> Any:
    if isinstance(v, str) and v.strip() == "":
        return None
    return v


class VitalsIn(BaseModel):
    hr: Optional[float] = Field(None, description="Heart rate, beats per minute")
    rr: Optional[float] = Field(None, description="Respiratory rate, breaths per minute")
    spo2: Optional[float] = Field(None, description="Oxygen saturation, percent")
    sbp: Optional[float] = Field(None, description="Systolic blood pressure, mmHg")
    dbp: Optional[float] = Field(None, description="Diastolic blood pressure, mmHg")
    temp_c: Optional[float] = Field(None, description="Temperature in Celsius")
    consciousness: Optional[Consciousness] = Field(
        None, description="AVPU level: alert, voice, pain, unresponsive"
    )
    on_oxygen: Optional[bool] = Field(None, description="Whether the patient is on supplemental oxygen")

    @field_validator("hr", "rr", "spo2", "sbp", "dbp", "temp_c", mode="before")
    @classmethod
    def _coerce_numeric(cls, v: Any) -> Any:
        v = _blank(v)
        if isinstance(v, str):
            try:
                return float(v.strip())
            except ValueError:
                return v
        return v

    @field_validator("on_oxygen", mode="before")
    @classmethod
    def _coerce_bool(cls, v: Any) -> Any:
        v = _blank(v)
        if isinstance(v, str):
            low = v.strip().lower()
            if low in ("true", "1", "yes", "y"):
                return True
            if low in ("false", "0", "no", "n"):
                return False
        return v

    @field_validator("consciousness", mode="before")
    @classmethod
    def _coerce_cons(cls, v: Any) -> Any:
        v = _blank(v)
        if isinstance(v, str):
            return v.strip().lower()
        return v

    def as_dict(self) -> dict:
        return self.model_dump()


class IntakeIn(BaseModel):
    age: int = Field(..., description="Adult age in years (18-120)")
    sex: Sex
    complaint_text: str = Field(..., min_length=1, max_length=600)
    complaint_lang: ComplaintLang = "auto"
    vitals: VitalsIn = Field(default_factory=VitalsIn)
    history: list[HistoryFlag] = Field(default_factory=list)

    @field_validator("history", mode="before")
    @classmethod
    def _history_none(cls, v: Any) -> Any:
        return [] if v is None else v

    @field_validator("history")
    @classmethod
    def _dedupe_history(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(v))

    def as_state_dict(self) -> dict:
        return {
            "age": self.age,
            "sex": self.sex,
            "complaint_text": self.complaint_text.strip(),
            "complaint_lang": self.complaint_lang,
            "history": list(self.history),
            "vitals": self.vitals.as_dict(),
        }


class ReadingIn(BaseModel):
    vitals: VitalsIn = Field(default_factory=VitalsIn)


class OverrideIn(BaseModel):
    new_urgency: int = Field(..., ge=1, le=5, description="Corrected priority level (1=Immediate .. 5=Low)")
    reason: str = Field(..., min_length=3, max_length=300, description="Mandatory reason for the correction")
    pin_to_top: bool = False
    actor: str = Field("Staff", max_length=40)

    @field_validator("actor", mode="before")
    @classmethod
    def _actor(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            return "Staff"
        return str(v).strip()[:40]

    @field_validator("reason")
    @classmethod
    def _reason(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("A reason of at least 3 characters is required.")
        return v


class OverrideClearIn(BaseModel):
    actor: str = Field("Staff", max_length=40)
    reason: str = Field("Override cleared", max_length=300)

    @field_validator("actor", mode="before")
    @classmethod
    def _actor(cls, v: Any) -> Any:
        if v is None or (isinstance(v, str) and not v.strip()):
            return "Staff"
        return str(v).strip()[:40]


# ---------------------------------------------------------------------------
# Gemini structured-output schemas (strict JSON; guardrail-checked afterwards)
# ---------------------------------------------------------------------------
class ComplaintExtraction(BaseModel):
    """Structured intake extraction. Never a diagnosis or urgency decision."""
    category: ComplaintCategory
    red_flags: list[RedFlag] = Field(default_factory=list, max_length=8)
    onset: Onset
    history_mentions: list[HistoryFlag] = Field(default_factory=list, max_length=9)
    symptom_summary: str = Field(..., min_length=3, max_length=160)
    confidence: float = Field(..., ge=0.0, le=1.0)


class ExplanationRefinement(BaseModel):
    """Grounded plain-language reason. Must only use facts/evidence supplied."""
    reason: str = Field(..., min_length=8, max_length=260)
    cited_evidence_ids: list[str] = Field(default_factory=list, max_length=4)


class ShiftBriefOut(BaseModel):
    summary: str = Field(..., min_length=8, max_length=500)


class GeminiProbe(BaseModel):
    """Tiny structured-output health probe used only to clear a stale outage state."""
    ok: bool = True
