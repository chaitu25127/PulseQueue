"""Generate the deterministic synthetic demo cohort fixture (data/seed/demo_cohort.json).

100% synthetic: fictional ages, complaints and vitals. No real patient data.
Produces:
  - initial: 8 seed patients present when the demo board starts
  - surge:   4 batches x 40 arrivals, each batch spread over 60 simulated minutes
             (2 flagged `featured` for live Gemini per batch); some with scheduled
             follow-up readings (deterioration / recovery / recheck).
             Batch 1 keeps external keys surge-01..surge-40, batch 2 surge-41..surge-80, etc.

Run from repo root:
    python -m scripts.make_demo_cohort
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from backend.app.ai.lexicon import CATEGORY_PHRASES, PREFIXES, SUFFIXES
from backend.app.clinical import thresholds as T
from ml_training.generate_cohort import CAT_PROBS

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "seed" / "demo_cohort.json"
SEED = 20261219

LANG_MIX = [("en", 1.0)]
LANG_TO_CODE = {"en": "en"}

# Deliberately chosen target levels for each 40-arrival surge batch (shuffled deterministically)
SURGE_LEVELS = [1] * 3 + [2] * 8 + [3] * 10 + [4] * 10 + [5] * 9
SURGE_BATCHES = 4

INITIAL = [
    {
        "key": "demo-01", "age": 64, "sex": "male", "complaint_lang": "en",
        "complaint_text": "Sir, severe chest pain since 40 minutes, heavy pressure in chest and sweating, pain spreading to left arm.",
        "history": ["hypertension", "smoker"],
        "vitals": {"hr": 112, "rr": 24, "spo2": 93, "sbp": 96, "dbp": 62, "temp_c": 36.9, "consciousness": "alert", "on_oxygen": False},
    },
    {
        "key": "demo-02", "age": 27, "sex": "female", "complaint_lang": "en",
        "complaint_text": "High fever since yesterday with chills and body ache, vomiting twice since morning.",
        "history": [],
        "vitals": {"hr": 104, "rr": 18, "spo2": 97, "sbp": 108, "dbp": 68, "temp_c": 39.4, "consciousness": "alert", "on_oxygen": False},
    },
    {
        "key": "demo-03", "age": 52, "sex": "male", "complaint_lang": "en",
        "complaint_text": "Doctor, I am breathless since morning, cannot breathe properly, used inhaler but no relief.",
        "history": ["copd_or_asthma"],
        "vitals": {"hr": 106, "rr": 24, "spo2": 93, "sbp": 128, "dbp": 80, "temp_c": 37.2, "consciousness": "alert", "on_oxygen": False},
    },
    {
        "key": "demo-04", "age": 58, "sex": "male", "complaint_lang": "en",
        "complaint_text": "Fever and weakness since two days, dizziness when standing up.",
        "history": ["diabetes", "hypertension"],
        "vitals": {"hr": 94, "rr": 18, "spo2": 96, "sbp": 116, "dbp": 74, "temp_c": 38.2, "consciousness": "alert", "on_oxygen": False},
    },
    {
        "key": "demo-05", "age": 31, "sex": "female", "complaint_lang": "en",
        "complaint_text": "Doctor, fever and cough for two days, came for a routine checkup.",
        "history": [],
        "vitals": {"hr": None, "rr": None, "spo2": None, "sbp": None, "dbp": None, "temp_c": None, "consciousness": None, "on_oxygen": None},
    },
    {
        "key": "demo-06", "age": 46, "sex": "male", "complaint_lang": "en",
        "complaint_text": "Doctor, severe pain since last night, weakness and fever, dizziness and tiredness.",
        "history": [],
        "vitals": {"hr": 112, "rr": 20, "spo2": 97, "sbp": 102, "dbp": 66, "temp_c": 37.6, "consciousness": "alert", "on_oxygen": False},
    },
    {
        "key": "demo-07", "age": 72, "sex": "female", "complaint_lang": "en",
        "complaint_text": "Suddenly face drooping on one side and cannot move right arm, speech is slurred since 30 minutes.",
        "history": ["hypertension"],
        "vitals": {"hr": 88, "rr": 18, "spo2": 95, "sbp": 186, "dbp": 104, "temp_c": 36.8, "consciousness": "alert", "on_oxygen": False},
    },
    {
        "key": "demo-08", "age": 35, "sex": "male", "complaint_lang": "en",
        "complaint_text": "Road accident 20 minutes ago, hit by a vehicle, deep cut on head and not responding properly.",
        "history": [],
        "vitals": {"hr": 128, "rr": 32, "spo2": 86, "sbp": 84, "dbp": 56, "temp_c": 36.5, "consciousness": "pain", "on_oxygen": True},
    },
]


def _pick(rng: random.Random, pairs: list[tuple[str, float]]) -> str:
    r = rng.random()
    acc = 0.0
    for val, p in pairs:
        acc += p
        if r <= acc:
            return val
    return pairs[-1][0]


def _vitals_for(level: int, cat: str, rng: random.Random, *, partial: bool = True) -> dict:
    s = max(0.0, min(4.5, (5 - level) + rng.gauss(0.0, 0.30)))
    sv = 0.72 * s
    is_breath = cat == "breathlessness"
    is_fever = cat == "fever_infection"
    is_altered = cat == "altered_consciousness"
    hr = 72 + 13.0 * sv + rng.gauss(0, 8.0)
    rr = 14 + 4.0 * sv + rng.gauss(0, 1.5 + 0.25 * sv) + (1.0 if is_breath else 0.0)
    spo2 = 98.5 - 2.6 * sv - (1.0 if is_breath else 0.0) + rng.gauss(0, 1.1)
    sbp = 126 - 10.5 * sv + rng.gauss(0, 9.0)
    dbp = sbp * (0.62 + rng.gauss(0, 0.045))
    temp = 36.7 + 0.30 * sv + (0.6 if is_fever else 0.0) + rng.gauss(0, 0.30)
    hr_i = int(max(38, min(178, round(hr))))
    rr_i = int(max(8, min(44, round(rr))))
    spo2_i = int(max(62, min(100, round(spo2))))
    sbp_i = int(max(64, min(214, round(sbp))))
    sbp_i = max(sbp_i, 70)
    dbp_i = int(max(36, min(sbp_i - 18, round(dbp))))
    temp_f = round(max(34.6, min(41.2, temp)), 1)
    if is_altered:
        cons = rng.choice(["voice", "voice", "pain", "unresponsive"])
    elif level == 1 and rng.random() < 0.35:
        cons = rng.choice(["voice", "pain"])
    else:
        cons = "alert"
    on_oxygen = bool(spo2_i <= 92 or (level <= 2 and rng.random() < 0.35))
    v = {
        "hr": hr_i, "rr": rr_i, "spo2": spo2_i, "sbp": sbp_i, "dbp": dbp_i, "temp_c": temp_f,
        "consciousness": cons, "on_oxygen": on_oxygen,
    }
    if partial:
        for key in ("hr", "rr", "spo2", "sbp", "dbp", "temp_c", "consciousness"):
            if rng.random() < 0.08:
                v[key] = None
        if v["sbp"] is None or v["dbp"] is None:
            v["dbp"] = None
        if v["on_oxygen"] is None:
            v["on_oxygen"] = False
    return v


def _text_for(cat: str, group: str, rng: random.Random) -> str:
    phrases = CATEGORY_PHRASES[cat][group]
    phrase = rng.choice(phrases)
    pre = rng.choice(PREFIXES[group])
    suf = rng.choice(SUFFIXES[group])
    text = f"{pre}{phrase}{suf}".strip()
    return " ".join(text.split())[:240]


def _deteriorated(v: dict, rng: random.Random, *, strong: bool = True) -> dict:
    """Guaranteed trend triggers relative to the previous vitals (synthetic)."""
    out = dict(v)
    hr = v.get("hr") if v.get("hr") is not None else 92
    rr = v.get("rr") if v.get("rr") is not None else 18
    spo2 = v.get("spo2") if v.get("spo2") is not None else 96
    sbp = v.get("sbp") if v.get("sbp") is not None else 116
    temp = v.get("temp_c") if v.get("temp_c") is not None else 37.2
    cons = v.get("consciousness") or "alert"
    order = ["alert", "voice", "pain", "unresponsive"]
    if strong:
        out["spo2"] = max(66, int(round(spo2 - rng.randint(7, 10))))
        out["rr"] = min(44, int(round(rr + rng.randint(6, 9))))
        out["hr"] = min(175, int(round(hr + rng.randint(20, 28))))
        out["sbp"] = max(70, int(round(sbp - rng.randint(20, 28))))
        out["dbp"] = max(42, int(round((v.get("dbp") or 72) - rng.randint(10, 16))))
        out["temp_c"] = round(min(41.0, temp + rng.uniform(0.2, 0.9)), 1)
        out["consciousness"] = order[min(3, order.index(cons) + 1)]
        out["on_oxygen"] = True
    else:
        out["spo2"] = max(66, int(round(spo2 - rng.randint(3, 5))))
        out["rr"] = min(44, int(round(rr + rng.randint(4, 5))))
        out["hr"] = min(175, int(round(hr + rng.randint(14, 22))))
        out["sbp"] = max(70, int(round(sbp - rng.randint(8, 16))))
        out["temp_c"] = round(min(41.0, temp + rng.uniform(0.0, 0.6)), 1)
        out["on_oxygen"] = True
    return out


def _improved(v: dict, rng: random.Random) -> dict:
    out = dict(v)
    out["spo2"] = min(100, int(round((v.get("spo2") or 94) + rng.randint(2, 4))))
    out["rr"] = max(12, int(round((v.get("rr") or 22) - rng.randint(2, 4))))
    out["hr"] = max(58, int(round((v.get("hr") or 104) - rng.randint(8, 16))))
    out["sbp"] = min(210, int(round((v.get("sbp") or 110) + rng.randint(6, 12))))
    out["dbp"] = min((out["sbp"] or 130) - 20, int(round((v.get("dbp") or 70) + rng.randint(2, 8))))
    out["temp_c"] = round(max(36.2, (v.get("temp_c") or 37.6) - rng.uniform(0.4, 0.9)), 1)
    out["consciousness"] = "alert"
    out["on_oxygen"] = False
    return out


def _build_surge_batch(rng: random.Random, batch_no: int, start_index: int) -> list[dict]:
    """Build one 40-arrival surge batch; external keys/labels continue across batches."""
    levels = list(SURGE_LEVELS)
    rng.shuffle(levels)
    categories = list(T.COMPLAINT_CATEGORIES)
    surge: list[dict] = []
    n = len(levels)
    for i, level in enumerate(levels):
        cat = rng.choices(categories, weights=list(CAT_PROBS[level]), k=1)[0]
        group = _pick(rng, LANG_MIX)
        partial = level >= 3 and rng.random() < 0.35
        vitals = _vitals_for(level, cat, rng, partial=partial)
        # keep at least one core vital present in surge records
        if all(vitals.get(k) is None for k in ("hr", "rr", "spo2", "sbp")):
            vitals["hr"] = int(80 + rng.randint(0, 20))
            vitals["spo2"] = int(95 + rng.randint(0, 4))
        delay = round((i + 1) * 60.0 / (n + 1) + rng.uniform(-0.5, 0.5), 2)
        delay = max(0.5, min(59.5, delay))
        idx = start_index + i
        rec = {
            "key": f"surge-{idx:02d}",
            "external_key": f"surge-{idx:02d}",
            "display_label": f"Surge-{idx:02d}",
            "batch": batch_no,
            "source": "surge",
            "simulated": True,
            "featured": i in (0, 6),  # first arrival + one mid-arrival get live Gemini
            "delay_sim_min": delay,
            "intended_level": level,
            "intended_category": cat,
            "age": int(max(18, min(88, round(rng.gauss(43, 16))))),
            "sex": rng.choices(["male", "female", "other"], weights=[0.52, 0.46, 0.02], k=1)[0],
            "complaint_lang": LANG_TO_CODE[group],
            "lang_group": group,
            "complaint_text": _text_for(cat, group, rng),
            "history": [h for h in T.HISTORY_FLAGS if rng.random() < (0.30 if h == "smoker" else 0.09)],
            "vitals": vitals,
            "followups": [],
        }
        surge.append(rec)

    # --- scheduled follow-ups ---------------------------------------------------------
    # deterministic selection from arrival indices: deterioration, recovery, recheck
    def add_followup(idx: int, offset_min: float, kind: str, rng_local: random.Random) -> None:
        rec = surge[idx]
        base = rec["vitals"]
        if kind == "deteriorate":
            fu = _deteriorated(base, rng_local, strong=bool(rng_local.random() < 0.6))
        elif kind == "worsen_mild":
            fu = _deteriorated(base, rng_local, strong=False)
        elif kind == "improve":
            fu = _improved(base, rng_local)
        else:
            fu = dict(base)
            if fu.get("hr") is not None:
                fu["hr"] = int(fu["hr"] + rng_local.randint(-4, 4))
            if fu.get("spo2") is not None:
                fu["spo2"] = int(min(100, fu["spo2"] + rng_local.randint(-1, 1)))
            if fu.get("rr") is not None:
                fu["rr"] = int(fu["rr"] + rng_local.randint(-1, 1))
        rec["followups"].append({
            "after_sim_min": offset_min, "kind": kind,
            "note": f"Synthetic follow-up reading ({kind})",
            "vitals": fu,
        })

    add_followup(9, 9.0, "deteriorate", rng)     # Surge-10: clear escalation after 9 simulated minutes
    add_followup(17, 11.0, "deteriorate", rng)   # Surge-18
    add_followup(25, 7.0, "worsen_mild", rng)    # Surge-26
    add_followup(30, 10.0, "improve", rng)       # Surge-31
    add_followup(22, 6.0, "recheck", rng)        # Surge-23
    add_followup(4, 14.0, "worsen_mild", rng)    # Surge-05
    for idx in (11, 33):
        add_followup(idx, round(rng.uniform(8, 16), 1), "improve", rng)
    return surge


def build() -> dict:
    rng = random.Random(SEED)

    initial = []
    for idx, p in enumerate(INITIAL, start=1):
        rec = dict(p)
        rec.update({
            "external_key": p["key"], "display_label": None, "source": "seed_demo",
            "simulated": True, "featured": False,
        })
        initial.append(rec)

    surge: list[dict] = []
    per_batch = len(SURGE_LEVELS)
    for batch_no in range(1, SURGE_BATCHES + 1):
        surge.extend(_build_surge_batch(rng, batch_no, start_index=1 + (batch_no - 1) * per_batch))

    return {
        "version": "demo-cohort-1.1.0",
        "note": "100% synthetic fictional patients for a research prototype. No real patient data.",
        "sim_minutes": 60,
        "surge_batches": SURGE_BATCHES,
        "initial": initial,
        "surge": surge,
    }


def main() -> None:
    data = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[demo_cohort] wrote {OUT} initial={len(data['initial'])} surge={len(data['surge'])} "
          f"batches={data['surge_batches']} followups={sum(len(s['followups']) for s in data['surge'])}")


if __name__ == "__main__":
    main()
