# PulseQueue — AI Triage Co-Pilot

[![CI](https://github.com/chaitu25127/PulseQueue/actions/workflows/ci.yml/badge.svg)](https://github.com/chaitu25127/PulseQueue/actions/workflows/ci.yml)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/chaitu25127/PulseQueue)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![Synthetic data only](https://img.shields.io/badge/data-synthetic%20only-3ddc97)

**EPOCH ZERO Hackathon · Problem Statement 2.4: "Forty Patients, One Hour"**

> **Live demo:** https://pulsequeue-g7py.onrender.com — public Render Docker web service
> (free plan: the first visit after 15 min idle may take ~30–60 s to wake; synthetic data
> resets on redeploy). Deploy your own with the
> [Render Blueprint](https://render.com/deploy?repo=https://github.com/chaitu25127/PulseQueue)
> (`render.yaml`); without `GEMINI_API_KEY` it still runs in visible DEGRADED MODE.

A casualty-desk queue that accepts **partial intake**, rejects **impossible vitals**, ranks the
room by urgency **with a one-line reason**, **re-scores on new readings** with an explicit
*"what changed"* alert, and lets staff **override with a mandatory reason** into an
**immutable, hash-chained audit log**.

> ⚠️ **Research prototype for synthetic data only. Not a medical device and not clinically
> validated. Decision support only — staff make the final decision; nothing here diagnoses.**

Everything the UI shows is generated from **100 % synthetic patients** (fictional profiles,
simulated vitals, template-generated complaints). No real patient data is used anywhere.

---

## Why this exists

In a mass-casualty hour the hard part is not knowing NEWS2 — it is **holding 40 partial
dossiers in your head while they change under you**. PulseQueue makes three things explicit
that paper boards hide:

1. **Every priority carries its reason and its provenance** (ML suggestion vs. deterministic
   safety floor vs. staff override) — never an unexplained number.
2. **Every change is announced**: a re-scored patient raises a "what changed" alert that
   names the vitals that moved (`SpO2 96→88, RR 20→29, NEWS2 4→19`).
3. **Nothing fails silently**: if Gemini is down, the queue keeps working on local NLP +
   deterministic templates under a loud **DEGRADED MODE** banner, and the audit trail records
   it.

## The five problem-statement requirements → where they live

| PS requirement | Implementation |
| --- | --- |
| Partial intake accepted; impossible vitals rejected | `POST /api/patients` accepts complaint-only rows (5 missing core vitals → deterministic `missing_core_vitals` floor, flagged `confirm_with_patient`); impossible values (HR 420, SpO2 130) return `422 validation_failed` **and nothing is stored** |
| Ordered queue with urgency + one-line reason | `GET /api/queue` — `machine_urgency`/`effective_urgency` 1–5, single-line `reason` with `reason_source`, sorted urgency → pinned → expected level → arrival |
| Re-score on new readings with explicit "what changed" | `POST /api/patients/{id}/readings` → `alert` (`deterioration` / `priority_escalated` / `deterioration_observed` / `priority_reduced`) with `from/to`, `change_summary`, plus WS `deterioration_alert` |
| Staff override + mandatory reason + immutable record | `POST /api/patients/{id}/override` (reason ≥ 3 chars enforced, model suggestion preserved), append-only `overrides` + `audit_log` tables with SHA-256 hash chain (`GET /api/audit/verify`) |
| Level-Up: surge simulator, deterioration while waiting, mistakes caught | `POST /api/simulate/surge` (40 patients / 60 sim-min per batch, 4 batches / 160 patients total, 40 s real by default), `POST /api/simulate/deteriorate` injector, guardrails that reject unsafe LLM output with fallback |

---

## Architecture

One FastAPI process, zero build step, zero external CDNs — the browser talks REST + WebSocket
to the same origin that serves the static vanilla-JS board.

```
                       ┌──────────────────────────────────────────────┐
  browser (vanilla JS) │  FastAPI  uvicorn backend.app.main:app       │
   REST  /api/*   ─────┤                                              │
   WS    /ws      ─────┤  ConnectionManager (snapshot / score_published│
   static /       ─────┤        / deterioration_alert / override_... / │
                       │        mode_changed / surge_update)          │
                       │                                              │
                       │  LangGraph StateGraph  (InMemorySaver,        │
                       │   thread_id = patient_id)                    │
                       │   validate_intake → structure_complaint →    │
                       │   build_features → score_risk →              │
                       │   retrieve_evidence → explain →              │
                       │   guardrail_check → publish_score            │
                       │      │           │            │              │
                       │      ▼           ▼            ▼              │
                       │  HistGB model   Hybrid      Gemini           │
                       │  + NEWS2/qSOFA  retriever   gemini-3.1-      │
                       │  + safety floors BM25+TFIDF flash-lite       │
                       │    (rules only)  + 1-hop KG  (text ONLY)     │
                       │                                              │
                       │  sqlite3 (WAL)      logs/traces.jsonl        │
                       │  patients / readings / score_events /        │
                       │  overrides / audit_log  ← SHA-256 chain      │
                       └──────────────────────────────────────────────┘
```

**The safety rule that shapes everything:** Gemini never ranks, never diagnoses, never picks
a priority. It only (a) structures free-text complaints, (b) refines an explanation that is
grounded in pre-computed evidence, (c) drafts a shift brief. Ranking is
`min(ML level, deterministic safety floor)` — floors can only *raise* urgency, never lower it.

### Deterministic safety floors (`clinical-rules-1.0.0`)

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

### Urgency scale

`1 Immediate` · `2 Emergent` · `3 Urgent` · `4 Standard` · `5 Low priority`
(queue sorts ascending; staff overrides pin first inside their band).

---

## Honest results (synthetic holdout, n = 3 000 — **not** clinical validation)

Full tables: [`reports/metrics.json`](reports/metrics.json), model card:
[`MODEL_CARD.md`](MODEL_CARD.md) and the in-app `/model-card.html`.

| System | Accuracy | Under-triage | Severe under | Over-triage |
| --- | --- | --- | --- | --- |
| NEWS2-only baseline | 0.500 | 0.308 | 0.034 | 0.192 |
| ML argmax | 0.761 | 0.132 | 0.001 | 0.107 |
| ML + cost policy (under = 4×) | 0.668 | 0.046 | **0.000** | 0.286 |
| **Full system (+ safety floors)** | 0.540 | **0.034** | **0.000** | 0.426 |

- **The full system deliberately over-triages** (floors raise 18.3 % of cases): on a
  mass-casualty board a false "you can wait" is the catastrophic error, an extra escort is not.
- **Missing-data stress** (mask SpO2+RR): NEWS2-only under-triage jumps to 0.399 — the full
  system holds at **0.023** (severe 0.0003) because the missing-vitals floors engage.
- **Calibration honesty:** sigmoid calibration was tried and *rejected* — it made ECE worse
  (0.0450 → 0.0732 on the calibration split), so the raw HGB probabilities ship.
- Offline AI-layer evals (no LLM): **52/52 cases, all 5 gates pass** —
  `python -m scripts.run_evals` → [`reports/eval_report.json`](reports/eval_report.json).
  Classification 44/44 (en/hi/hi-Romanized/te/te-Romanized), guardrails 32/32
  (22/22 unsafe drafts rejected, 10/10 safe drafts accepted — 0 over-rejections),
  injection 4/4 blocked, schema rejection 3/3, retrieval R@3 = 1.0.
- **Tests: 130 passing** (`python -m pytest -q`, ~27 s) covering clinical rules, ML artifact
  honesty, guardrails, pipeline fail-safe paths, API/WS/surge/reset end-to-end, and audit
  tamper detection.

---

## Quick start (local)

```powershell
# 1. dependencies (Python 3.12)
pip install -r requirements.txt

# 2. secrets — copy and fill in; never commit .env
Copy-Item .env.example .env
#    set GEMINI_API_KEY=... (your Google AI Studio key)

# 3. optional: verify the live Gemini path end-to-end
python scripts/smoke_gemini.py

# 4. run (auto-seeds 8 synthetic patients on boot)
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** → intake form, live queue, shift brief, surge simulator,
audit drawer, degraded-mode toggle. API docs at `/api/docs`.

No Gemini key? The app still runs: every LLM step falls back to local NLP + deterministic
templates under a visible DEGRADED MODE banner (this is also exactly what the tests exercise).

### Verification commands

```powershell
python -m pytest -q                 # 130 tests: rules, ML, guardrails, API, audit chain
python -m scripts.run_evals         # 52/52 offline AI evals → reports/eval_report.json
python scripts/smoke_gemini.py      # live Gemini smoke: extraction + explanation + brief
node --check frontend/app.js        # frontend syntax (optional, Node required)
```

### Retraining (optional, all synthetic)

```powershell
python -m ml_training.generate_cohort      # preview a synthetic cohort (prints summary)
python -m ml_training.train_urgency        # generates 15 000 synthetic rows (seed 20261219),
                                           #   fits HistGB, writes urgency_model.joblib + reports/metrics.json
python -m ml_training.train_complaint_nlp  # → complaint_nlp.joblib + reports/complaint_nlp_metrics.json
```

---

## Docker / Hugging Face Spaces

```powershell
docker build -t pulsequeue .
docker run --rm -p 7860:7860 -e GEMINI_API_KEY=... -e SEED_ON_START=true pulsequeue
# → http://localhost:7860
```

The image uses the core `requirements.txt` (TF-IDF hybrid retrieval, no torch), so it stays
small and boots in seconds.

**Render (free plan, blueprint included):** open the
[Render Blueprint](https://render.com/deploy?repo=https://github.com/chaitu25127/PulseQueue),
sign in with GitHub, keep the free instance, paste `GEMINI_API_KEY` when prompted (optional)
and deploy. `render.yaml` sets `DEMO_MODE=true`, `SEED_ON_START=true`, health check `/healthz`
and lets Render inject `PORT`, which the container already honours (`--port ${PORT:-7860}`).
Free instances sleep after 15 minutes idle, so the first request can take ~30–60 s to wake;
the SQLite demo DB is ephemeral and re-seeds the 8 synthetic patients on boot.

**Hugging Face Spaces (Docker):** create a *Docker* Space, push this repo, set
`GEMINI_API_KEY` in the Space's secrets. Note: HF now requires a **PRO subscription** to host
Docker Spaces on `cpu-basic` (static Spaces stay free), so the script below only works on a
PRO account. It stages just git-tracked files, prepends the Space metadata to the uploaded
README, sets the secret, waits for `RUNNING` and smoke-tests the live URL:

```powershell
hf auth login                          # once, with a write token
python scripts/deploy_hf.py            # → https://<your-username>-pulsequeue.hf.space
```

## Environment variables (`.env`)

| Key | Default | Meaning |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(empty)* | Google AI Studio key — **only** in `.env`, git-ignored |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Flash-class model used for text structuring/explanation |
| `GEMINI_TIMEOUT_MS` | `15000` | Per-call deadline (SDK requires ≥ 10 s) |
| `EMBEDDING_BACKEND` | `tfidf` | `tfidf` = BM25 + TF-IDF hybrid (no torch); `auto` tries dense and flags degraded on failure |
| `DATABASE_PATH` | `data/pulsequeue.db` | SQLite file (WAL) |
| `DEMO_MODE` | `true` | Enables surge/reset controls |
| `SEED_ON_START` | `true` | Seeds 8 synthetic patients on boot |
| `PORT` | `8000` | Container port (HF sets this) |
| `LANGFUSE_*` | *(empty)* | Optional; absent → reported `not_configured`, local JSONL tracing always works |

---

## Repository map

```
backend/app/          FastAPI service: routes/, service.py, pipeline/ (LangGraph nodes),
                      clinical/ (NEWS2, qSOFA, safety floors), ml/ (predictor + artifacts),
                      ai/ (local NLP, guardrails, prompts, templates, Gemini client),
                      rag/ (retriever + knowledge graph), db.py (hash-chained audit)
frontend/             Vanilla HTML/JS/CSS board + model card page (no build, no CDN)
data/                 Synthetic seed cohort, protocols, KG, 91-case eval set
ml_training/          Cohort generator + retraining scripts (all synthetic)
scripts/              run_evals, smoke_gemini, make_demo_cohort
tests/                130 tests (pytest)
reports/              metrics.json, eval_report.json, training logs
docs/                 ARCHITECTURE.md, SAFETY_CASE.md, DEMO_SCRIPT.md
MODEL_CARD.md         Model card (mirrors /model-card.html)
SUBMISSION_CHECKLIST.md  Hackathon submission steps
```

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — data model, pipeline, WS events, degraded mode
- [`docs/SAFETY_CASE.md`](docs/SAFETY_CASE.md) — hazards → controls → tests mapping
- [`MODEL_CARD.md`](MODEL_CARD.md) — intended use, metrics, limitations
- [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) — 2–3 minute video shot list
- [`SUBMISSION_CHECKLIST.md`](SUBMISSION_CHECKLIST.md) — forms, portal, video, deadline

## Security & data notes

- `.env` is git-ignored and never echoed into logs or traces; traces record prompt/response
  metadata and non-PII excerpts only.
- Audit log is append-only at the database level (SQLite triggers reject UPDATE/DELETE) and
  hash-chained (`sha256(prev_hash + canonical(event))`) — `GET /api/audit/verify` re-checks
  the whole chain and returns the head hash.
- Synthetic patients are labelled `simulated: true` and `source: seed_demo | surge | intake`.

**Rotate your Gemini API key after the hackathon** — it was pasted into chat during setup.
