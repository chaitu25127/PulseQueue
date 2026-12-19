# PulseQueue — Demo Script (2–3 min video)

**Goal:** show all five PS bullets + the Level-Up items, with the honest degraded-mode story.
Everything is synthetic; say the disclaimer once at the top.

**Setup (before recording):** `uvicorn backend.app.main:app --port 8000` → open
`http://localhost:8000`. Board seeded with 8 synthetic patients. Optional:
`python scripts/smoke_gemini.py` beforehand so the live-Gemini path is warm.

| # | Time | Screen / action | Narration beats (say out loud) |
| --- | --- | --- | --- |
| 1 | 0:00–0:10 | Full board, banner visible | "PulseQueue — an AI triage co-pilot for a casualty desk. Synthetic data only, research prototype, not a medical device — staff make every decision." |
| 2 | 0:10–0:30 | **New intake**, type a complaint only (no vitals), submit | "**Partial intake accepted**: complaint-only row is scored anyway. A deterministic missing-vitals floor refuses to call an unmeasured patient low priority, and the card flags 'confirm with patient'." |
| 3 | 0:30–0:45 | Submit an intake with impossible vitals (HR 420 / SpO2 130) | "**Impossible vitals rejected** — 422, field-level errors, *nothing stored*. Refuse, don't guess." |
| 4 | 0:45–1:05 | Point at the queue: rank, one-line reason, badges | "**Ordered queue with urgency + one-line reason.** Each card shows where the priority came from — ML suggestion, safety floor, or staff override." |
| 5 | 1:05–1:30 | Open a patient → **New reading** → paste a worsening set (SpO2 88, RR 29, SBP 82) | "**Re-score on new readings with an explicit what-changed alert**: 'SpO2 96→88, RR 20→29, NEWS2 4→19 — Urgent→Immediate', broadcast live to every board." |
| 6 | 1:30–1:50 | **Staff override** to L5 with a pin, then try saving without a reason | "**Override with a mandatory reason** — blank reason is refused. The model's suggestion is preserved next to the override, and clearing is its own append-only row." |
| 7 | 1:50–2:00 | **Audit drawer** → Verify chain | "Immutable record: append-only tables, SHA-256 hash chain, verified live — tampering breaks the chain." |
| 8 | 2:00–2:25 | **Demo controls → Surge** (40 patients / 60 sim-min) and watch alerts appear; optionally run a 2nd/3rd/4th batch live | "**Level-Up: surge simulator** — 40 patients in 60 simulated minutes, deterioration while waiting raises 'what changed' alerts (Surge-10, Surge-18) through the exact same pipeline. It can be loaded up to 4 times — a fresh 40-patient batch each run — for heavier load." |
| 9 | 2:25–2:45 | **Health JSON** link in Demo controls (or point at the Gemini status pill) | "**Fail-safe, never fail-silent**: if Gemini is down, the queue keeps running on local NLP + deterministic templates under a DEGRADED MODE banner. Ranking never needed the LLM." |
| 10 | 2:45–3:00 | **Shift brief** → then reset | "A grounded shift brief from structured counts — guardrail-checked, falls back to the template if Gemini invents a number. Reset wipes synthetic data and starts a fresh audit chain." |

## Optional B-roll / cutaways (if time)

- README honest-results table: 3.4 % under-triage vs 30.8 % NEWS2 baseline, and the
  deliberate 42.6 % over-triage trade-off.
- Terminal: `python -m pytest -q` → **128 passed**; `python -m scripts.run_evals` → **52/52**.
- `docs/ARCHITECTURE.md` ASCII diagram for 2 seconds while narrating "one FastAPI process,
  LangGraph pipeline, ML + rules rank, Gemini only structures text."

## Recording tips

- 1440×1000, browser zoom 100 %, no other tabs; keep the DEGRADED MODE banner visible when
  talking about fail-safes.
- Do **not** show `.env`, the API key, or any terminal command containing the key — rotate the
  key after the hackathon anyway.
- End on the disclaimer line: "synthetic data, research prototype, staff make every decision."
