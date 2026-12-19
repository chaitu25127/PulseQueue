# PulseQueue — Architecture

Research prototype. Synthetic data only. Not a medical device.

## 1. Shape of the system

A **single FastAPI process** serves three things from one origin:

1. **REST API** (`/api/*`) — every mutating action (intake, reading, override, simulator),
   every read (queue, patient detail, audit, traces, health, model card).
2. **WebSocket** (`/ws`) — live board updates; reconnect-safe because every connection starts
   with a complete versioned snapshot.
3. **Static frontend** (`/`) — vanilla HTML/JS/CSS, no build step, no external CDNs, so the
   demo works offline and behind hospital-style proxies.

```
browser ──REST──► routes/* ──► PulseQueueService ──► TriagePipeline (LangGraph)
       └─WS────► ConnectionManager ◄── broadcasts ◄──┘        │
                                                              ├─ ML  HistGradientBoosting (urgency)
                     sqlite3 WAL (patients, readings,        ├─ rules NEWS2 / qSOFA / safety floors
                       score_events, overrides, audit_log)   ├─ NLP local char-n-gram classifier
                     logs/traces.jsonl (JSONL mirror)        ├─ RAG BM25+TF-IDF+KG retrieval
                                                             └─ LLM  Gemini (text only)
```

Process layout (`backend/app/`):

| Module | Responsibility |
| --- | --- |
| `main.py` | `create_app()`, lifespan, error handlers → uniform `{"detail": {code, message, errors}}`, WS endpoint, static mount |
| `service.py` | The orchestrator: single entry point to scoring (`_execute`), snapshot/item shapes, override + clear, brief, outage toggle, reset, seeding |
| `pipeline/` | LangGraph `StateGraph` (8 nodes, `InMemorySaver`, `thread_id = patient_id`) |
| `clinical/` | `thresholds.py` (NEWS2/qSOFA bands, red-flag lexicon, trend thresholds), `rules.py` (safety floors, `RULES_VERSION`), `urgency.py` (queue sort key, labels) |
| `ml/` | `predictor.py` (artifact loader + decision rule), `features.py` (55-feature builder), artifacts in `ml/artifacts/` |
| `ai/` | `complaint_nlp.py` (local classifier), `lexicon.py`, `guardrails.py`, `prompts.py`, `templates.py`, `gemini_client.py` (timeouts, one retry, fail-safe) |
| `rag/` | `loader.py` (protocol docs → chunks), `retriever.py` (hybrid BM25+TF-IDF RRF + KG boost), `kg.py` |
| `db.py` | Schema, append-only triggers, hash-chained audit, filters, chain verification |
| `simulator.py` | Surge (40 patients / 60 sim-min), follow-up readings, deterioration injector, reset |
| `observability.py` | `HealthTracker` (degraded-mode state machine) + `Tracer` (JSONL mirror, optional Langfuse) |
| `ws.py` | Connection manager + broadcast with dead-connection cleanup |

## 2. The scoring pipeline

`LangGraph StateGraph`, compiled once with `InMemorySaver`. Every invocation builds a **fresh
state** (`build_initial_state`) so a per-patient checkpointer thread can never leak stale
values from an earlier reading into a new score.

```
START → validate_intake ──invalid──► END            (422, nothing stored)
              │valid
              ▼
     structure_complaint → build_features → score_risk
              │                (55 features, NaN-native)      │
              ▼                                               ▼
     retrieve_evidence                              local NLP → Gemini (optional)
              │               BM25 ⊕ TF-IDF RRF(k=60) + KG 1-hop boost
              ▼
          explain  ── Gemini refines template reason; citations must match [E#] markers
              ▼
     guardrail_check  ── reject diagnosis claims, invented numbers, unsafe text
              │            (rejected → deterministic template fallback, flagged)
              ▼
       publish_score  ── floors applied, alert built, payload persisted,
              │          audit event + WS broadcast
             END
```

**Node contracts worth knowing:**

- `validate_intake` — pydantic + clinical range checks (HR 420, SpO2 130, DBP > SBP,
  age < 0, …). On failure it sets `halt`, the conditional edge goes to END, and the route
  returns `422 validation_failed` with field-level errors. **Nothing is written.**
- `structure_complaint` — deterministic red-flag extraction runs *first*; then local NLP
  classifies (English, char n-gram). Gemini is only consulted when allowed and healthy;
  if the local guess is unconfident (e.g. negated/attenuated phrasing), the category falls
  back to `other` with a `local_extraction_low_confidence` quality flag rather than pretending
  certainty. LLM output that fails guardrails is discarded with
  `llm_extraction_rejected_by_guardrail`.
- `score_risk` — HistGB probabilities → cost policy → `ml_level`. If the model artifact failed
  to load, a deterministic rule scorer takes over and the failure is flagged (fail-safe, never
  fail-silent).
- `explain` — the reason is **always** built from deterministic facts first (template), in
  plain English. Gemini may refine it, but only if: Gemini is available, mode is `live`,
  and the refined text passes guardrails *and* cites existing evidence IDs. Otherwise the
  template stands and the source is recorded (`template_local`, `template_fallback`,
  `template_guardrail_fallback`, `template_only_simulated`).
- `publish_score` — computes the alert (`build_alert`), persists one `score_events` row
  (payload = `score-payload-1.0`), appends the audit event, broadcasts.

### Determinism / re-score contract

`machine_urgency = min(ml_level, floor_level)` — floors only raise. `effective_urgency`
is the staff override if one is active, else `machine_urgency`. A re-score recomputes
`machine_urgency` but **never** clears an active override; the alert says explicitly when a
worsening trend was observed while an override is in force.

## 3. Data model (SQLite, WAL)

| Table | Role | Protection |
| --- | --- | --- |
| `patients` | identity + complaint + provenance (`source`, `simulated`, `display_label`) | ordinary |
| `readings` | one row per vitals set (`seq` unique per patient) | ordinary |
| `score_events` | one row per score; `payload_json` holds the full pipeline payload | `UNIQUE(patient_id, seq)` |
| `overrides` | append-only rows, `action ∈ {override, clear}`, keeps `model_suggestion` + `machine_urgency` as recorded | UPDATE/DELETE triggers reject |
| `audit_log` | append-only, `prev_hash`/`entry_hash` SHA-256 chain | UPDATE/DELETE triggers reject |
| `meta` | chain head, rules/model versions, run counters | ordinary |

**Audit chain:** `entry_hash = sha256(prev_hash + canonical_json({ts, event_type, patient_id,
actor, summary, data}))`. Genesis `prev_hash = 0…0` after a demo reset. `GET /api/audit/verify`
recomputes the entire chain and returns `{ok, entries, checked, head_hash, error}` — tests also
prove tampering is *detected* (edited row, deleted row → `entry_hash_mismatch` /
`prev_hash_mismatch`).

Event types: `service_started`, `patient_arrived`, `reading_recorded`, `score_published`,
`staff_override`, `override_cleared`, `system_mode_changed`, `demo_reset`.

## 4. Live updates (WebSocket)

| Message | When | Payload highlights |
| --- | --- | --- |
| `snapshot` | on connect, on `refresh`, after reset | `queue, counts, mode, alerts, surge, urgency_scale, queue_version, disclaimer` |
| `score_published` | every accepted intake/reading/surge score | `item, cause, queue, counts, queue_version` |
| `deterioration_alert` | only warning/critical alerts | `alert` (type, severity, from/to, `change_summary`) |
| `override_recorded` | override or clear | `item, override, queue, counts` |
| `mode_changed` | degraded-mode toggle | `mode, llm_force_down, queue_version` |
| `surge_update` | simulator progress | `surge` status/arrived/scored/follow-ups |
| `pong` | reply to client `ping` | `server_time` |

The frontend additionally polls `/api/queue` while `seeding` is true (background seed tasks
finish after boot without a broadcast).

## 5. Degraded mode (fail-safe, never fail-silent)

`HealthTracker` owns a small state machine; `mode()` returns
`{degraded, reasons[], banner, gemini{state, enabled, last_error, failure_count}, ...}`.

| Situation | Behaviour | User sees |
| --- | --- | --- |
| No/invalid API key, `GEMINI_DISABLED=true` | Gemini never called; local NLP + templates | DEGRADED MODE banner, `gemini_unavailable` |
| Live call times out / 5xx (one retry on fast 429/5xx, never 504) | same fallback for that patient; next intake re-probes | banner + `reason_source=template_fallback` |
| Demo outage toggle (`POST /api/system/gemini-outage`) | forces the failure path deliberately, audited | `mode_changed` broadcast |
| Guardrail rejects Gemini output | deterministic template reason used | `template_guardrail_fallback`, quality flag |
| `template_only` (bulk surge) | LLM never attempted — by design, not degraded | `template_only_simulated`, no banner |
| Model artifact missing | deterministic rule scorer, flagged | health `model.error` non-null |
| Retriever dense backend missing | BM25+TF-IDF hybrid (default, not degraded) | health `retriever.degraded=false` |

Ranking **never** depends on Gemini. The worst case for any LLM failure is a deterministic
template reason — the priority itself comes from ML + clinical rules.

## 6. Simulator

- **Surge** (`POST /api/simulate/surge`): replays `data/seed/demo_cohort.json` — 4 batches of 40
  synthetic arrivals, each batch spread over 60 simulated minutes (compressed to `real_seconds`,
  default 40 s) with 8 follow-up readings (2 hard deteriorations, 2 mild worsenings, 3 improvements
  and 1 recheck). Each call loads the next unused batch (batch 1 = `surge-01..40`, batch 2 =
  `surge-41..80`, … up to 160 surge patients) without needing a reset, so judges can run the surge
  up to 4 times on the same board. Featured arrivals normally call Gemini; `featured_gemini=0`
  runs the whole batch through local NLP + templates (`llm_mode=template_only`), which is what
  the test suite asserts (zero LLM calls, monkeypatched to fail loudly).
- **Deterioration injector** (`POST /api/simulate/deteriorate`): picks (or accepts) a patient
  and adds a strong worsening reading — used in the demo to show the "what changed" alert on
  demand.
- **Reset** (`POST /api/simulate/reset`, demo mode only): cancels runs, wipes synthetic tables,
  drops/recreates the append-only triggers, starts a **new** audit chain with a `demo_reset`
  genesis entry, and reseeds the 8 initial patients (all 4 surge batches become available again).
- All batches used without reset → `409 surge_batches_exhausted`; surge while running → `409
  surge_running`.

## 7. Retrieval & knowledge base

`data/protocols/*.md` (NEWS2, qSOFA, red flags, escalation trends, casualty SOP) → 24 chunks
from 5 docs; `data/kg/clinical_kg.json` — 44 nodes (`clinical-kg-1.0.0`) with protocol links
used for a 1-hop boost. Scoring: reciprocal-rank fusion (k=60) of BM25 and TF-IDF channels
(`tfidf+bm25`), top-3 evidence per score. Dense embeddings (`sentence-transformers`) are
optional via `EMBEDDING_BACKEND=auto` and simply reported in `/api/health` when absent.

## 8. Observability

- `logs/traces.jsonl` — one JSON line per pipeline step / guardrail / fallback / score
  (`kind, trace_id, patient_id, status, latency_ms, data`), no secrets, no raw PII.
  Tail endpoint: `GET /api/traces?limit=…`.
- Langfuse is **optional**: keys absent → `langfuse: not_configured` (honest, not a failure).
- `/api/health` reports DB counts, model version, retriever stats, mode, surge state, seeding
  flag, pipeline node list — this is the endpoint the demo and tests read.

## 9. Error contract

Every failure is `{"detail": {"code", "message", "errors"?}}`:

| HTTP | code | meaning |
| --- | --- | --- |
| 422 | `validation_failed` | field-level errors; "Nothing was stored" |
| 404 | `patient_not_found` | unknown patient |
| 409 | `no_active_override` / `surge_running` / `surge_batches_exhausted` | state conflicts, explicit |
| 403 | `reset_disabled` | reset attempted outside demo mode |
| 500 | `internal_error` | "nothing was silently applied" |

## 10. Versioning

| Artefact | Version |
| --- | --- |
| Urgency model | `urgency-hgb-1.0.1` |
| Features | `features-1.0.0` |
| Clinical rules | `clinical-rules-1.0.0` |
| Complaint NLP / lexicon | `complaint-nlp-1.0.0` / `lexicon-1.0.0` |
| Knowledge graph | `clinical-kg-1.0.0` |
| Prompts | `intake-extract-v1`, `explain-refine-v2`, `shift-brief-v1` |
| Score payload | `score-payload-1.0` |
| Demo cohort | `demo-cohort-1.1.0` |
| Offline eval suite | `pulsequeue-offline-ai-evals 1.0.0` |

Versions are embedded in `/api/health`, `/api/model-card` and every audit `service_started`
event so a screenshot can always be tied to the exact rules that produced it.
