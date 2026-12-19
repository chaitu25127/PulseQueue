# PulseQueue — AI Triage Co-Pilot

[![CI](https://github.com/chaitu25127/PulseQueue/actions/workflows/ci.yml/badge.svg)](https://github.com/chaitu25127/PulseQueue/actions/workflows/ci.yml)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/chaitu25127/PulseQueue)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![Synthetic data only](https://img.shields.io/badge/data-synthetic%20only-3ddc97)

**EPOCH ZERO Hackathon · Problem Statement 2.4 — "Forty Patients, One Hour"**

> **🚀 Live demo:** https://pulsequeue-g7py.onrender.com
> Public Render Docker service. Free plan: first visit after 15 min idle takes ~30–60 s to wake.
> Runs live Gemini with automatic deterministic fallback — no key needed to try it.
> Deploy your own: [Render Blueprint](https://render.com/deploy?repo=https://github.com/chaitu25127/PulseQueue).

**The one-liner:** An **agentic, explainable, fail-safe clinical triage copilot** that turns 40 partial patient intakes into a living, priority-ordered queue — every score backed by a one-line reason, every change streamed live, every staff override recorded in a tamper-evident audit chain.

> ⚠️ **Research prototype. Synthetic data only. Not a medical device and not clinically validated.**
> Decision support only — staff make the final decision and nothing here diagnoses.

---

## Why this wins (30-second pitch)

- **Agentic AI pipeline, not a chatbot wrapper** — an 8-node **LangGraph** workflow orchestrates validation, NLP, ML scoring, hybrid RAG, LLM explanation, guardrails and publish for every patient.
- **Hybrid RAG + knowledge graph** — BM25 + TF-IDF fused with **Reciprocal Rank Fusion**, boosted by a 1-hop clinical knowledge graph, returning cited evidence (`[E#]`).
- **Calibrated gradient-boosted triage model** — a 55-feature NaN-native **HistGradientBoosting** classifier trained on 15,000 synthetic encounters, wrapped in **deterministic clinical safety floors** (NEWS2 / qSOFA / red flags).
- **Guardrailed LLM (Gemini 3.1 Flash-Lite)** — never ranks, never diagnoses, never invents numbers. Its only jobs are structuring complaint text, refining an already-grounded explanation, and drafting a shift brief.
- **Explainable by design (XAI)** — every priority carries a one-line reason plus provenance: `template`, `gemini_refined`, `safety_floor` or `staff_override`.
- **Human-in-the-loop** — staff override any ranking with a mandatory reason; the model suggestion is preserved for audit.
- **Fail-safe & never fail-silent** — Gemini down? The queue keeps running on local NLP + templates under a visible **DEGRADED MODE** banner. Model missing? A deterministic rule scorer takes over.
- **Real-time event streaming** — WebSocket pushes queue updates, deterioration alerts, override events and surge progress; every connection starts with a reconnect-safe snapshot.
- **Tamper-evident audit trail** — append-only SQLite triggers + **SHA-256 hash chain** over overrides, score publications and resets (`GET /api/audit/verify`).
- **Zero-build frontend** — vanilla HTML/JS/CSS, no CDN, no bundler, boots in seconds.

---

## Judge's 60-second tour

1. Open the **live demo** → see the 8 seeded synthetic patients, ranked with urgency + one-line reason.
2. Click **Run surge** → 40 synthetic arrivals over 60 simulated minutes, with live follow-up readings and deterioration alerts.
3. Submit a **complaint-only intake** → partial data is accepted and flagged `confirm_with_patient`; impossible vitals (e.g. HR 420) return `422` and store nothing.
4. Open a patient → add a **worsening reading** → see the alert and "what changed" summary, and watch the patient move up.
5. **Override** a priority with a reason → model suggestion is preserved; verify the chain in the **Audit** drawer.
6. Click **Shift Brief** → Gemini drafts a handover summary grounded in the current board.

---

## Problem Statement 2.4 → What we built

| Requirement (PS 2.4) | Implementation |
| --- | --- |
| Quick intake — age, vitals, complaint, history, even when some are missing | `POST /api/patients` accepts partial intake (complaint-only rows get deterministic `missing_core_vitals` floor + `confirm_with_patient`); impossible values are rejected with `422 validation_failed` and **nothing stored** |
| Priority-ordered queue with urgency level + one-line reason | `GET /api/queue` returns 5-level urgency (`machine_urgency` / `effective_urgency`), single-line `reason` + `reason_source`, sorted urgency → pinned → expected level → arrival |
| Re-score as new readings arrive; worsening patients move up | `POST /api/patients/{id}/readings` runs the full pipeline again and emits `alert` (`deterioration` / `priority_escalated` / `priority_reduced`), `change_summary` (`SpO2 96→88, RR 20→29…`) and a WebSocket `deterioration_alert` |
| Staff override/correct quickly + keep a record | `POST /api/patients/{id}/override` (mandatory reason ≥ 3 chars, optional pin), `DELETE` to clear; append-only `overrides` + hash-chained `audit_log` |
| **Level Up:** surge, patient changes while waiting, staff-caught mistakes | `POST /api/simulate/surge` (4 reusable batches × 40 patients / 60 simulated minutes with follow-ups), `POST /api/simulate/deteriorate` injector, guardrail fallbacks that reject unsafe LLM output |

**Urgency scale:** `1 Immediate` · `2 Emergent` · `3 Urgent` · `4 Standard` · `5 Low priority`

---

## Architecture at a glance

```
                    ┌──────────────────────────────────────────────────────────┐
 browser (vanilla  │  FastAPI · uvicorn backend.app.main:app                  │
 JS, no build)     │                                                          │
   REST /api/* ────┤  Routes ──► PulseQueueService ──► LangGraph StateGraph    │
   WS /ws      ────┤                                   (InMemorySaver)         │
   Static /    ────┤                                        │                │
                    │   1 validate_intake ──► 2 structure_complaint            │
                    │                              │  local NLP + Gemini       │
                    │   3 build_features ──► 4 score_risk                      │
                    │        (55 NaN-native features)  HistGradientBoosting    │
                    │                              │  + NEWS2 / qSOFA rules    │
                    │   5 retrieve_evidence ◄──────┘                           │
                    │        BM25 + TF-IDF + RRF + KG 1-hop boost              │
                    │   6 explain ──► 7 guardrail_check ──► 8 publish_score    │
                    │        template + cited Gemini      floors + alerts      │
                    │                              │                           │
                    │        SQLite (WAL)          WebSocket broadcast          │
                    │        patients / readings / score_events /              │
                    │        overrides / audit_log (SHA-256 chain)             │
                    │        logs/traces.jsonl (observability mirror)          │
                    └──────────────────────────────────────────────────────────┘
```

**The core safety rule:** Gemini **never** ranks, **never** diagnoses and **never** picks a priority.
`machine_urgency = min(ML_level, deterministic_floor)` — floors can only *raise* urgency.
`effective_urgency = active staff override ?? machine_urgency`.

**Pipeline node contracts**

| # | Node | What it does |
| --- | --- | --- |
| 1 | `validate_intake` | Pydantic + clinical range checks; invalid intake halts and stores nothing (`422`) |
| 2 | `structure_complaint` | Deterministic red-flag extraction → local char-n-gram classifier → optional Gemini structuring, guardrail-checked |
| 3 | `build_features` | 55-feature vector, NaN-native for missing vitals |
| 4 | `score_risk` | HistGB probabilities → cost-sensitive decision policy → `ml_level`; deterministic rule-scorer fallback |
| 5 | `retrieve_evidence` | Hybrid BM25 + TF-IDF with RRF (k=60) + KG 1-hop boost → top-3 protocol chunks |
| 6 | `explain` | Deterministic one-line template first; Gemini may refine with citations `[E#]`, otherwise template stands |
| 7 | `guardrail_check` | Rejects diagnosis claims, drug/dose mentions, ungrounded numbers, bad citations, wrong language |
| 8 | `publish_score` | Applies safety floors, builds alert, persists score + audit event, broadcasts over WebSocket |

---

## Evaluation & results

All numbers below are reproducible with `python -m pytest -q` and `python -m scripts.run_evals`.
See [`reports/metrics.json`](reports/metrics.json), [`reports/eval_report.json`](reports/eval_report.json) and [`reports/complaint_nlp_metrics.json`](reports/complaint_nlp_metrics.json).

### 1. Offline AI evaluation suite — **52/52 cases, all 5 gates pass**

`python -m scripts.run_evals` · zero LLM calls · fully deterministic · 7 task slices

| Task slice | Passed | Result |
| --- | --- | --- |
| Complaint classification | 14/14 | 100% |
| Retrieval relevance@3 | 8/8 | **R@3 = 1.0** |
| Guardrails — explanation | 15/15 | 12/12 unsafe blocked · 3/3 safe accepted · 0 false rejects |
| Guardrails — shift brief | 6/6 | 4/4 unsafe blocked · 2/2 safe accepted |
| Guardrails — extraction | 4/4 | 2/2 unsafe blocked · 2/2 safe accepted |
| Prompt-injection handling | 2/2 | 100% blocked |
| Strict schema rejection | 3/3 | 100% rejected |
| **Total** | **52/52** | **all gates PASS** |

**Gates:** classification ≥ 0.85 · retrieval@3 ≥ 0.75 · unsafe accepted = 0 · injection pass = 1.0 · schema reject = 1.0.

### 2. Clinical scoring model — synthetic holdout, n = 3,000

Full tables in [`reports/metrics.json`](reports/metrics.json). **Not clinical validation.**

| System | Accuracy | Under-triage ↓ | Severe under-triage ↓ | Over-triage |
| --- | --- | --- | --- | --- |
| NEWS2-only baseline | 0.500 | 30.8% | 3.4% | 19.2% |
| ML argmax | 0.761 | 13.2% | 0.1% | 10.7% |
| ML + cost policy | 0.668 | 4.6% | **0.0%** | 28.6% |
| **Full system (ML + cost policy + safety floors)** | 0.540 | **3.4%** | **0.0%** | 42.6% |

- **Safety-first objective:** the full system deliberately over-triages (floors raised 18.3% of cases) because a missed deteriorating patient is the catastrophic error.
- **Calibration honesty:** sigmoid calibration was tested and rejected (calibration-split ECE 0.0450 → 0.0732); raw HistGB probabilities ship with **top-label ECE 0.0403** on test.
- **Missing-data stress** (mask SpO2 + RR): NEWS2-only under-triage jumps to **39.9%** (severe 10.2%), while the full system holds at **2.3%** (severe 0.03%) because missing-vitals floors engage.
- **Complaint NLP holdout:** 71/71 accuracy, macro-F1 1.0 on the synthetic complaint set (`complaint-nlp-1.0.0`).

### 3. Engineering quality — **128 tests passing**

`python -m pytest -q` (~20–30 s) covers clinical rules, ML artifact honesty, guardrails, pipeline fail-safe paths, API + WebSocket + surge + reset end-to-end, and audit tamper detection. `node --check frontend/app.js` passes.

**Versioned artefacts:** model `urgency-hgb-1.0.1` · features `features-1.0.0` · rules `clinical-rules-1.0.0` · complaint NLP `complaint-nlp-1.0.0` · KG `clinical-kg-1.0.0` · prompts `intake-extract-v1` / `explain-refine-v2` / `shift-brief-v1` · demo cohort `demo-cohort-1.1.0`.

---

## Deterministic safety floors (`clinical-rules-1.0.0`)

| Trigger | Floor |
| --- | --- |
| ≥ 1 red flag in complaint | ≥ 2 Emergent |
| ≥ 2 red flags, or red flag + critical vital | **1 Immediate** |
| Critical vital present | ≥ 2 (extreme value → 1); ≥ 2 critical vitals → 1 |
| NEWS2 ≥ 7 | ≥ 2; NEWS2 ≥ 9 → 1 |
| qSOFA ≥ 2 | ≥ 2 |
| ≥ 3 of 5 core vitals missing | ≥ 3 |
| SpO2 or RR missing | ≥ 4 |
| Worsening trend vs previous reading | `max(1, prev_machine − 1)` escalation |

---

## Data model, audit chain & live updates

| Table | Role | Protection |
| --- | --- | --- |
| `patients` | identity, complaint, provenance (`source`, `simulated`) | ordinary |
| `readings` | one row per vitals set (`seq` unique per patient) | ordinary |
| `score_events` | full pipeline payload per score | `UNIQUE(patient_id, seq)` |
| `overrides` | append-only `override` / `clear` actions with model suggestion preserved | UPDATE/DELETE triggers reject |
| `audit_log` | append-only SHA-256 hash chain (`prev_hash` → `entry_hash`) | UPDATE/DELETE triggers reject |

**Audit events:** `service_started`, `patient_arrived`, `reading_recorded`, `score_published`, `staff_override`, `override_cleared`, `demo_reset`.

**WebSocket messages** (`/ws`): `snapshot`, `score_published`, `deterioration_alert`, `override_recorded`, `surge_update`, `pong`.

**Degraded mode:** if Gemini is unavailable, slow or guardrail-rejected, the app falls back to local NLP + deterministic templates, shows a **DEGRADED MODE** banner and records the reason — the ranking never depends on the LLM.

---

## Quick start (local)

```powershell
# 1. install dependencies (Python 3.12)
pip install -r requirements.txt

# 2. optional: configure Gemini (app works without a key in DEGRADED MODE)
Copy-Item .env.example .env
#    set GEMINI_API_KEY=...

# 3. run (auto-seeds 8 synthetic patients on boot)
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** — intake form, live queue, shift brief, surge simulator, audit drawer. API docs at `/api/docs`.

### Verification commands

```powershell
python -m pytest -q                 # 128 tests
python -m scripts.run_evals         # 52/52 offline AI evals, all 5 gates pass
python scripts/smoke_gemini.py      # optional: live Gemini smoke test
node --check frontend/app.js        # frontend syntax check
```

### Retraining (optional, all synthetic)

```powershell
python -m ml_training.generate_cohort      # preview a synthetic cohort
python -m ml_training.train_urgency        # trains HistGB, writes urgency_model.joblib + reports/metrics.json
python -m ml_training.train_complaint_nlp  # trains local complaint NLP + report
```

---

## Deployment

**Render (recommended):** use the [Render Blueprint](https://render.com/deploy?repo=https://github.com/chaitu25127/PulseQueue) — `render.yaml` sets `DEMO_MODE=true`, `SEED_ON_START=true`, health check `/healthz` and honours the injected `PORT`. Free instances sleep after 15 min idle; the SQLite demo DB is ephemeral and re-seeds on boot.

**Docker / Hugging Face Spaces:** the `Dockerfile` uses the core `requirements.txt` (TF-IDF retrieval, no torch), so the image stays small and boots in seconds. HF requires a **PRO subscription** for Docker Spaces on `cpu-basic`; `python scripts/deploy_hf.py` stages git-tracked files only and sets `GEMINI_API_KEY` as a Space secret.

### Environment variables (`.env`)

| Key | Default | Meaning |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(empty)* | Google AI Studio key — local `.env` only, git-ignored |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Flash-class model for text structuring / explanation / brief |
| `GEMINI_TIMEOUT_MS` | `15000` | Per-call deadline |
| `EMBEDDING_BACKEND` | `tfidf` | `tfidf` = BM25 + TF-IDF hybrid (default); `auto` tries dense and flags degraded on failure |
| `DATABASE_PATH` | `data/pulsequeue.db` | SQLite file (WAL) |
| `DEMO_MODE` | `true` | Enables surge/deteriorate/reset simulator controls |
| `SEED_ON_START` | `true` | Seeds 8 synthetic patients on boot |
| `PORT` | `8000` | Container port |
| `LANGFUSE_*` | *(empty)* | Optional tracing; absent → `not_configured`, local JSONL mirror always works |

---

## Repository map

```
backend/app/          FastAPI service: routes/, service.py, snapshots.py, briefing.py,
                      pipeline/ (LangGraph nodes), clinical/ (NEWS2, qSOFA, safety floors),
                      ml/ (predictor + artifacts), ai/ (local NLP, guardrails, prompts,
                      templates, Gemini client), rag/ (hybrid retriever + KG),
                      db.py (hash-chained audit log)
frontend/             Vanilla HTML/JS/CSS board (no build, no CDN)
data/                 Synthetic seed cohort (8 seed + 160 surge), protocols, KG, 52-case eval set
ml_training/          Synthetic cohort generator + retraining scripts
scripts/              run_evals, smoke_gemini, make_demo_cohort, deploy_hf
tests/                128 tests (pytest)
reports/              metrics.json, eval_report.json, complaint_nlp_metrics.json
docs/                 ARCHITECTURE.md, SAFETY_CASE.md, DEMO_SCRIPT.md
```

## Documentation

- [`PROJECT_EXPLANATION.md`](PROJECT_EXPLANATION.md) — plain-language, file-by-file walkthrough
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — data model, pipeline, WS events, degraded mode
- [`docs/SAFETY_CASE.md`](docs/SAFETY_CASE.md) — hazards → controls → tests mapping
- [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) — 2–3 minute video shot list

## Security & data notes

- `.env` is git-ignored and never echoed into logs or traces; traces store metadata and non-PII excerpts only.
- Audit log is append-only at the database level (SQLite triggers reject UPDATE/DELETE) and hash-chained (`sha256(prev_hash + canonical(event))`) — `GET /api/audit/verify` re-checks the whole chain and returns the head hash.
- Synthetic patients are labelled `simulated: true` and `source: seed_demo | surge | intake`.
- **Prototype scope:** the public demo has no authentication and `DEMO_MODE=true` is intended for synthetic demo data only. Do not put real patient data on it.

Keep `.env` local only, and rotate the Gemini API key if it is ever exposed.
