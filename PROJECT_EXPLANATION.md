# PulseQueue — Project Explanation, File by File

Everything here is plain language. The project is **PulseQueue**, a research prototype ("AI Triage
Co-Pilot") that helps a casualty desk rank 40 partial patient dossiers by urgency, re-score them
when new vitals arrive, let staff override priorities (with a mandatory reason), and keep an
immutable, hash-chained audit log. **All data is synthetic; it is not a medical device.**

How to read this: one file = one job, grouped by folder. Each entry says what the file does and
what it is mainly for.

---

## Big picture (one paragraph)

A single FastAPI process serves a static vanilla-JS frontend (no build step), a REST API under
`/api/*`, and a WebSocket (`/ws`) for live updates. A LangGraph pipeline
(`validate_intake → structure_complaint → build_features → score_risk → retrieve_evidence →
explain → guardrail_check → publish_score`) turns a patient + vitals into a score that is stored,
alert-annotated, and broadcast. Scores combine a HistGradientBoosting model suggestion with
deterministic clinical rules (NEWS2, qSOFA, red flags, safety floors) and optional LLM help
(Gemini) that is only allowed to structure text / refine reasons — it never ranks, never
diagnoses, never sets a priority. If Gemini is down, the system falls back to local NLP +
deterministic templates and shows a DEGRADED MODE banner.

---

## Top level

- **README.md** — Project overview: what it is, the five problem-statement requirements, architecture sketch, safety floors, honest synthetic results, quick start, deployment notes, repo map and documentation links.
- **PROJECT_EXPLANATION.md** — This file: a plain-language, file-by-file tour of the repository.
- **Dockerfile** — Builds the app on `python:3.12-slim`: installs dependencies, copies `backend/`, `frontend/`, `data/` and `scripts/`, sets TF-IDF embeddings + demo mode, and runs uvicorn on `${PORT:-7860}`.
- **render.yaml** — Render Blueprint for a free Docker web service with health check `/healthz`, demo mode on, seeding on and optional `GEMINI_API_KEY`.
- **requirements.txt** — Pinned core runtime + test dependencies (FastAPI, uvicorn, pydantic, langgraph, google-genai, scikit-learn/joblib, rank-bm25, pytest, ...). No torch.
- **requirements-full.txt** — Optional full environment that adds `sentence-transformers` (dense embeddings, pulls torch) on top of `requirements.txt`.
- **.env.example** — Template for local settings/secrets (Gemini key/model/timeout, DB path, embedding backend, demo flags, optional Langfuse keys). Copy to `.env`; `.env` stays git-ignored.
- **.gitignore** — Keeps secrets and runtime state (`.env`, caches, `logs/`, SQLite files) out of git.
- **.dockerignore** — Keeps git metadata, secrets, caches, tests, training code, docs and generated reports out of the Docker build context.
- **.github/workflows/ci.yml** — GitHub Actions CI: runs frontend JS syntax check, the 130 pytest tests, the offline AI evals with gate verification, and builds + smoke-tests the Docker image (health, queue, audit verify, impossible-intake rejection).

---

## docs/

- **docs/ARCHITECTURE.md** — System shape, request/data flow, LangGraph pipeline stages, SQLite data model, WebSocket events, degraded-mode matrix and versioning table.
- **docs/SAFETY_CASE.md** — Safety case: hazards (H1–H12) mapped to controls and the tests that verify them, the defense-in-depth ranking chain, and explicit non-claims.
- **docs/DEMO_SCRIPT.md** — Two-to-three minute demo video shot list (10 beats) with narration cues, optional B-roll and recording tips.

---

## backend/app (the service)

### Bootstrap files

- **backend/app/main.py** — *Does this:* creates the FastAPI `app` via `create_app()`: wires lifespan (start/stop the service), registers all routers, custom exception handlers (`ServiceError`, request validation, unhandled → uniform `{"detail": {code, message, errors}}`), the `/ws` WebSocket endpoint (snapshot on connect, ping/pong, refresh), and mounts the static frontend with a JSON fallback at `/`. Runs with `uvicorn backend.app.main:app`.
  Mainly for: bootstrapping the whole HTTP + WebSocket surface of PulseQueue.
- **backend/app/config.py** — *Does this:* central configuration: `BASE_DIR`-relative paths, app name/version, disclaimer, and a pydantic-settings `Settings` class (Gemini key/model/timeout, DB path, trace file, demo mode, embedding backend, simulator defaults, Langfuse keys) with path helpers.
  Mainly for: one place to read settings and env vars.
- **backend/app/errors.py** — *Does this:* a `ServiceError` exception carrying an HTTP status, a machine-readable code, a message, and optional details, with a `to_detail()` serializer.
  Mainly for: letting service-layer errors reach the app handler with a consistent JSON shape.
- **backend/app/schemas.py** — *Does this:* Pydantic contracts shared by API, pipeline and Gemini structured outputs: vitals input coercion, `IntakeIn` / `ReadingIn` / `OverrideIn` / `OverrideClearIn` (override reason mandatory, min 3 chars; new_urgency 1–5), and Gemini output schemas (complaint extraction, explanation refinement, shift brief) with constrained enums/literals.
  Mainly for: single source of truth for request validation and LLM structured output shapes.

### Database / realtime plumbing

- **backend/app/db.py** — *Does this:* SQLite storage layer: schema (patients, readings, score_events, overrides, audit_log, meta), append-only triggers (UPDATE/DELETE rejected on event tables), a SHA-256 hash-chained audit log (`prev_hash` + canonical event JSON), chain verification, CRUD helpers, shared connection (WAL mode), and demo reset (drops triggers, clears synthetic rows, starts a new chain).
  Mainly for: persistence + tamper evidence for every patient, reading, score, override and audit event.
- **backend/app/ws.py** — *Does this:* a `ConnectionManager` that tracks WebSocket connections and broadcasts JSON messages to all connected clients, dropping dead sockets safely.
  Mainly for: fan-out of live board events (score published, alerts, overrides, surge updates) to the frontend.
- **backend/app/observability.py** — *Does this:* `HealthTracker` (tracks Gemini/embedding availability, failure counts, DEGRADED MODE state + reasons) and `Tracer` (JSONL trace mirror; optional Langfuse, reported as not configured if keys absent).
  Mainly for: degraded-mode signalling and local tracing.

### Service layer (the brain)

- **backend/app/service.py** — *Does this:* `PulseQueueService`: wires DB, WebSocket manager, HealthTracker, Gemini client, tracer, pipeline and simulator; loads the urgency model and retriever (fail-safe fallbacks); seeds demo data; per-patient locking; validation before storage; the scoring flow (runs the pipeline, publishes one score, broadcasts updates); intake/readings/override/clear/brief/outage toggle/reset; patient detail and audit access. Snapshot and brief formatting are delegated to `snapshots.py` and `briefing.py`.
  Mainly for: business rules, safety boundaries and event publication.
- **backend/app/snapshots.py** — *Does this:* read-side projection helpers: `build_queue_item()` turns a patient row + latest score + latest override into one queue card (priority, reason/provenance, clinical context, model signals, alert provenance), and `build_snapshot(service)` assembles the ordered queue, counts, mode and metadata sent over REST/WebSocket.
  Mainly for: a single, consistent view of board state.
- **backend/app/briefing.py** — *Does this:* shift-brief assembly: `brief_facts()` extracts the only facts a brief may mention, `template_brief()` builds the deterministic grounded fallback, and `build_brief(service)` optionally asks Gemini for a refinement, checks it with the brief guardrail and falls back on errors or rejections.
  Mainly for: grounded shift briefs that never invent numbers.
- **backend/app/simulator.py** — *Does this:* the surge simulator and deterioration injector: loads `data/seed/demo_cohort.json`, schedules 40 synthetic surge arrivals over 60 simulated minutes (with optional live-Gemini "featured" arrivals), schedules follow-up readings (hard deteriorations, mild worsenings, improvements, rechecks), and provides `_deteriorate_vitals()` / `next_deterioration_target()` for the deterioration injector.
  Mainly for: generating realistic synthetic workload (compressed clock) without inventing outcomes.

### Routes (HTTP surface)

- **backend/app/routes/patients.py** — *Does this:* thin HTTP routes: `POST /api/patients` (register intake, return first score), `POST /api/patients/{id}/readings` (new reading → re-score), `GET /api/patients/{id}` (patient detail with history, audit, overrides).
  Mainly for: HTTP surface for intake/readings/patient detail.
- **backend/app/routes/queue.py** — *Does this:* one route, `GET /api/queue`, returning the ordered queue snapshot.
  Mainly for: the queue view for the frontend.
- **backend/app/routes/overrides.py** — *Does this:* staff override endpoints: `POST /api/patients/{id}/override` (reason ≥ 3 chars enforced; no LLM; model suggestion preserved) and `POST /api/patients/{id}/override/clear`.
  Mainly for: human-in-the-loop override endpoints.
- **backend/app/routes/audit.py** — *Does this:* `GET /api/audit` (filters: limit, patient_id, event_type, after_id; chain verify on) and `GET /api/audit/verify`.
  Mainly for: inspecting the tamper-evident audit trail.
- **backend/app/routes/simulate.py** — *Does this:* surge, deteriorate, reset, surge state and shift brief endpoints: `POST /api/simulate/surge`, `POST /api/simulate/deteriorate`, `POST /api/simulate/reset` (demo only), `GET /api/simulate/surge`, `POST /api/brief`.
  Mainly for: driving the surge simulator, deterioration injection, demo reset and shift brief.
- **backend/app/routes/system.py** — *Does this:* `GET /healthz`, `GET /api/health` (DB counts, model status, retriever, mode, surge, seeding, pipeline node list), `POST /api/system/gemini-outage` (force Gemini down/up for the demo), `GET /api/traces`.
  Mainly for: operational/health endpoints and the outage demo toggle.

---

## backend/app/clinical (deterministic rules)

- **backend/app/clinical/thresholds.py** — *Does this:* constants and version: urgency scale (1 Immediate … 5 Low), NEWS2/qSOFA band thresholds, critical-vital trigger values, trend trigger deltas, safety-floor level map, vocabularies (complaint categories, red flags, history flags), human-readable labels.
  Mainly for: where the numbers live, so the rules never change silently.
- **backend/app/clinical/rules.py** — *Does this:* deterministic clinical rule functions (no LLM, no diagnosis): intake validation (age/sex/complaint/history/vitals plausibility, dbp<sbp, missingness), NEWS2 total/score with missing-value handling, qSOFA, critical-vital detection, `build_clinical_context`, trend detection between consecutive readings, and `apply_safety_floors` (floors can only raise machine urgency, never lower it).
  Mainly for: the safety rules that bound the model.
- **backend/app/clinical/urgency.py** — *Does this:* urgency labels/scale helpers plus the queue sort key (effective urgency, staff pin, expected urgency, arrival, patient id).
  Mainly for: consistent urgency naming and queue ordering.

---

## backend/app/ml (the model side)

- **backend/app/ml/features.py** — *Does this:* builds the 55-feature vector shared by training and live inference: numeric vitals, sex dummies, derived NEWS2/qSOFA/critical-vital/missingness counts, completeness, red-flag/category indicators, history indicators. Missing physiologic values stay NaN (HGB is NaN-native).
  Mainly for: turning a patient + vitals into model input.
- **backend/app/ml/predictor.py** — *Does this:* runtime wrapper for the HistGradientBoosting artifact (joblib): loads model + explainer, `predict()` returns class probabilities, ml_level via the cost policy, expected level, uncertainty, top SHAP factors. Fail-safe: if the artifact is missing, prediction fails loudly (logged) instead of silently.
  Mainly for: running the urgency model.
- **backend/app/ml/decision.py** — *Does this:* cost-sensitive multi-class decision rule: chooses the level minimizing expected cost (under-triage is more costly, especially for true level 1/2).
  Mainly for: the policy that turns raw probabilities into an urgency level (used in training and runtime).
- **backend/app/ml/artifacts/** — Trained runtime artifacts: `urgency_model.joblib`, `complaint_nlp.joblib`, `feature_meta.json` and `metrics.json` (evaluation tables used by tests and docs).

---

## backend/app/ai (LLM + local NLP)

- **backend/app/ai/complaint_nlp.py** — *Does this:* local complaint classifier (char n-gram TF-IDF + logistic regression, artifact-loaded via joblib; lexicon-keyword heuristic fallback), deterministic red-flag keyword extraction (negation-aware), English-only language resolution.
  Mainly for: complaint structuring without Gemini.
- **backend/app/ai/lexicon.py** — *Does this:* hand-authored English lexicon: category phrase lists, red-flag keyword phrases, negation prefixes/suffixes, `normalize_text`.
  Mainly for: shared vocabulary for local NLP, red-flag extraction and demo fixtures.
- **backend/app/ai/guardrails.py** — *Does this:* output guardrails for LLM content: rejects diagnoses, drugs/doses, ungrounded numbers, non-English script, multiline, too-long/short; enforces citation ids (only retrieved ids, cited in text, declared); checks extraction summaries (no injection echo, no forbidden content) and shift briefs.
  Mainly for: policing LLM output; bad output is rejected, not used.
- **backend/app/ai/gemini_client.py** — *Does this:* thin wrapper over the google-genai SDK: `generate_structured()` with JSON schema, bounded timeout, one retry for transient 429/5xx, usage/latency tracking, tracer recording, safe error classification/sanitization.
  Mainly for: talking to Gemini with timeouts and graceful failure.
- **backend/app/ai/prompts.py** — *Does this:* versioned prompt templates: intake extraction (controlled vocabulary only), explain refinement (rewrite template reason into one grounded sentence, cite `[E#]`), shift brief (from counts); plus user-prompt builders and `sanitize_user_text`.
  Mainly for: versioning the LLM prompts.
- **backend/app/ai/templates.py** — *Does this:* deterministic explanation templates in en/te/hi, built from score facts (red flags, critical vitals, NEWS2, trend, missing core, model top factors). Always built first.
  Mainly for: the guaranteed-availability fallback reason.

---

## backend/app/rag (evidence retrieval)

- **backend/app/rag/loader.py** — *Does this:* loads curated protocol markdown (NEWS2, qSOFA, red flags, casualty SOP, escalation trends) into EvidenceChunks; each `##` section becomes a chunk with a deterministic id.
  Mainly for: turning docs into citable evidence.
- **backend/app/rag/retriever.py** — *Does this:* `HybridRetriever`: BM25 + TF-IDF (always) or dense sentence embeddings (optional with graceful fallback + `degraded` flag); fused via Reciprocal Rank Fusion (k=60) plus a small knowledge-graph doc boost.
  Mainly for: finding evidence chunks relevant to a complaint/scoring context.
- **backend/app/rag/kg.py** — *Does this:* `ClinicalKG`: loads hand-authored JSON graph (nodes/edges); `expand()` does 1-hop expansion using alias terms and doc boosts.
  Mainly for: a small knowledge graph used for a retrieval boost.

---

## backend/app/pipeline (the scoring pipeline)

Graph: `validate_intake → structure_complaint → build_features → score_risk → retrieve_evidence → explain → guardrail_check → publish_score` (LangGraph StateGraph, InMemorySaver, `thread_id = patient_id`). `PIPELINE_NODES` in `graph.py` is the single source of truth for this order.

- **backend/app/pipeline/graph.py** — *Does this:* assembles the StateGraph and its edges; validation failure halts the graph; exports `PIPELINE_NODES`.
  Mainly for: pipeline wiring.
- **backend/app/pipeline/state.py** — *Does this:* `PipelineState` TypedDict, `merge_flags()` helper and `build_initial_state()` which pre-populates all keys so checkpointer threads never leak stale values.
  Mainly for: pipeline state plumbing.
- **backend/app/pipeline/context.py** — *Does this:* `AppContext` dataclass holding runtime services (settings, db, predictor, retriever, gemini, tracker, tracer) plus `llm_allowed()` policy (live mode, Gemini available, demo outage toggle off).
  Mainly for: giving pipeline nodes access to the runtime.
- **backend/app/pipeline/nodes/validate.py** — *Does this:* node 1: builds intake data from patient/reading, calls `clinical.rules.validate_intake`; on failure sets `halt=True` (→ END, 422, nothing stored).
  Mainly for: reject impossible vitals before anything is stored.
- **backend/app/pipeline/nodes/structure.py** — *Does this:* node 2: runs local complaint NLP always; tries Gemini extraction if LLM allowed; cross-checks category/red flags (agreement, local override on disagreement, red-flag union); falls back to local/lexicon result when Gemini is down or guardrails reject.
  Mainly for: structuring the free-text complaint into a controlled vocabulary.
- **backend/app/pipeline/nodes/features.py** — *Does this:* node 3: calls `ml.features.build_feature_dict` with validated vitals and extraction outputs; writes the numeric feature dict.
  Mainly for: turning vitals + extraction into model input.
- **backend/app/pipeline/nodes/scoring.py** — *Does this:* node 4: builds clinical context (NEWS2/qSOFA/critical vitals), computes trend vs previous reading/score if present, runs ML predictor with fail-safe to a rule proxy when unavailable, then applies deterministic safety floors; records degradation/quality flags.
  Mainly for: computing the model suggestion + floors + trend.
- **backend/app/pipeline/nodes/retrieval.py** — *Does this:* node 5: best-effort evidence retrieval using the retriever with query context from extraction/clinical/trend; handles retriever-unavailable and retrieval-failure paths gracefully.
  Mainly for: gathering evidence chunks for explanations.
- **backend/app/pipeline/nodes/explanation.py** — *Does this:* node 6: builds facts dict, always builds a deterministic template reason (`ai.templates`), then optionally asks Gemini to refine it (when live mode allowed and evidence exists), runs explanation guardrails; accepted LLM output replaces the template, otherwise the template stands.
  Mainly for: the one-line reason with provenance (template / template_fallback / gemini / template_guardrail_fallback).
- **backend/app/pipeline/nodes/guardrail.py** — *Does this:* node 7: final gate on the exact published sentence: checks single-line, length bounds, falls back to a minimal safe English sentence if violated.
  Mainly for: last-line safety before publishing.
- **backend/app/pipeline/nodes/publish.py** — *Does this:* node 8: builds the immutable score payload (schema version, model/floors/clinical/extraction/trend/evidence/explanation/audit info, effective urgency after staff overrides), creates the "what changed" alert (deterioration / priority_escalated / deterioration_observed / priority_reduced), appends the score event to the DB via `rt.db.append_score_event`.
  Mainly for: persisting the score + alert and handing off to broadcast.

---

## ml_training (training, all synthetic)

- **ml_training/generate_cohort.py** — *Does this:* synthetic cohort generator: latent severity → labels, correlated vitals, complaint categories, history flags, red flags; missingness is MCAR (10% per vital) plus "sparse intake". Run as `python -m ml_training.generate_cohort`.
  Mainly for: making synthetic training data.
- **ml_training/train_urgency.py** — *Does this:* trains/selects/calibrates the urgency model: generates cohort, stratified 60/20/20 split, fits raw HGB vs sigmoid-calibrated HGB, picks by lowest top-label ECE on the calibration split, searches a cost-sensitive decision policy with the deterministic safety floors, refits the chosen scorer, evaluates raw vs policy vs system vs NEWS2-only baseline, subgroup and missing-data stress tests, optional SHAP check; writes `urgency_model.joblib`, `feature_meta.json`, `metrics.json`.
  Mainly for: producing `backend/app/ml/artifacts/urgency_model.joblib`.
- **ml_training/train_complaint_nlp.py** — *Does this:* trains the local complaint classifier (char n-gram TF-IDF + LogisticRegression) on synthetic variants of the hand-authored English phrase lexicon; writes `complaint_nlp.joblib` and `complaint_nlp_metrics.json`.
  Mainly for: producing `backend/app/ml/artifacts/complaint_nlp.joblib`.
- **ml_training/evaluate.py** — *Does this:* evaluation utilities: `build_matrix`, `ece_score`, `compute_metrics` (accuracy, macro-F1, under/severe under-triage, over-triage, confusion, per-level recall, ECE), `baseline_news2`, `system_predictions` (applies safety floors on ML levels), `subgroup_metrics`, `mask_records` (stress test with extra missing vitals).
  Mainly for: scoring the models honestly.

---

## scripts (tools)

- **scripts/run_evals.py** — *Does this:* offline deterministic eval suite over 52 cases in `data/eval/eval_set.jsonl` (zero LLM calls): complaint NLP (category + red flags), hybrid retrieval (R@3), guardrails, strict schema rejection, prompt-injection handling; enforces gates and writes `reports/eval_report.json`.
  Mainly for: checking the offline AI layers (classification, retrieval, guardrails, injections).
- **scripts/smoke_gemini.py** — *Does this:* one-shot live Gemini connectivity + structured-output smoke test (intake extraction, grounded explanation, shift brief), each checked against guardrails; never prints secrets.
  Mainly for: verifying the live Gemini path end-to-end.
- **scripts/make_demo_cohort.py** — *Does this:* deterministically generates the demo cohort fixture `data/seed/demo_cohort.json`: 8 initial seed patients, 40 surge arrivals over 60 simulated minutes, 2 featured for live Gemini, scheduled follow-ups.
  Mainly for: regenerating demo data.
- **scripts/deploy_hf.py** — *Does this:* stages git-tracked files for a Hugging Face Docker Space, prepends Space metadata to a copy of the README, sets `GEMINI_API_KEY` as a secret, waits for `RUNNING` and smoke-tests the live URL.
  Mainly for: optional Hugging Face deployment.

---

## tests (130 tests)

- **tests/conftest.py** — *Does this:* shared pytest fixtures: offline isolated Settings (Gemini disabled, TF-IDF retrieval, temp DB/traces) and session-scoped `api_app` / `fake_app` built with TestClient.
  Mainly for: consistent test setup.
- **tests/test_clinical_rules.py** — unit tests for intake validation, NEWS2, qSOFA, critical vitals, trend/deterioration, safety floors (only raise priority), queue sort key.
- **tests/test_api_service.py** — end-to-end API/WebSocket tests: health, partial intake acceptance with missing-core floor, impossible intakes rejected (nothing stored), re-scoring with "what changed" alerts, overrides (reason ≥ 3 chars, pin, clear, conflicts), lookup errors, audit log + chain verify, brief fallback, trace tail endpoint, Gemini outage toggle, surge simulator (40 patients, follow-ups, no LLM calls), deterioration injector, demo reset.
- **tests/test_ai_layers.py** — tests for local complaint NLP (categories, red flags, negation), guardrails (injection echo, diagnosis claims, grounded numbers/ids, non-English script), prompt sanitization, templates (single-line, bounded, plain English), hybrid retriever, HealthTracker degraded mode, Gemini client retry policy, and the offline eval suite gates.
- **tests/test_ml_metrics.py** — regression gates over shipped artifacts: version agreement, predictor shape, honest calibration (sigmoid calibration was rejected because it did not lower ECE), policy selection targets, test-split safety gates (system under-triage ≤5%, severe ≤0.5%, floors raise 10–35%), missing-data stress, NLP metrics honesty, predictor outputs, cost-sensitive decision rule invariants.
- **tests/test_overrides_audit.py** — Database layer tests: SHA-256 audit chain from genesis, tamper detection (edited/deleted row), append-only triggers blocking updates/deletes, override history (append-only, active override, clear action), audit filters/pagination, reset_demo starting a new chain.
- **tests/test_pipeline.py** — LangGraph pipeline tests with a fake Gemini: live extraction + grounded explanation accepted; unsafe explanation rejected → template fallback; injected extraction summary rejected → local NLP fallback; intake timeout skips explanation and next intake re-probes; template_only mode never calls Gemini; force_down blocks LLM even when available; shift brief grounded vs ungrounded (invented number, diagnosis) with fallback.

---

## frontend (static board, no build)

- **frontend/index.html** — *Does this:* static board shell: top bar (brand, RESEARCH PROTOTYPE pill, WebSocket status pill, Gemini status pill, audit button), degraded/alert banners, disclaimer bar, stats strip, queue panel (intake form, refresh, queue list, seeding note), side panel (surge simulator card, shift brief card, change alerts card, demo controls: inject deterioration, Gemini outage toggle, reset) and overlays/drawers for intake, patient detail and audit.
  Mainly for: the visible board.
- **frontend/app.js** — *Does this:* vanilla JS, no build step; all text inserted via `textContent`/DOM nodes (XSS-safe). Helpers (DOM builder, formatting: times, percentages, labels for priorities/languages/reason sources/floor rule names/degraded reasons). Wiring: WebSocket snapshot/ping/refresh, queue rendering (urgency → pin → expected → arrival ordering), filterable stats, intake form, surge progress, brief, alerts feed, patient detail, audit drawer and demo controls.
  Mainly for: rendering the API + WebSocket data in the browser.
- **frontend/styles.css** — *Does this:* light clinical board theme: CSS variables for a navy palette, per-priority colors (P1 red … P5 gray), semantic colors (danger/warn/info/violet), card/panel/button/badge/chip/tag styles and responsive layout rules; no external assets or fonts.
  Mainly for: looks, with no external dependencies.

---

## data/ and reports/

- **data/seed/demo_cohort.json** — Deterministic synthetic demo fixture: 8 initial patients, 40 surge arrivals over 60 simulated minutes and scheduled follow-up readings.
- **data/eval/eval_set.jsonl** — 52-case offline evaluation set covering complaint categories, red flags, languages, guardrail cases and injections.
- **data/protocols/*.md** — Curated clinical protocol notes (NEWS2, qSOFA, red flags, casualty SOP, escalation trends) chunked by the retriever.
- **data/kg/clinical_kg.json** — Hand-authored knowledge graph used for retrieval boosts.
- **reports/metrics.json** — Full urgency-model evaluation report (safety floors, stress tests, subgroups).
- **reports/complaint_nlp_metrics.json** — Local complaint classifier holdout metrics.
- **reports/eval_report.json** — Output of `python -m scripts.run_evals` (52/52 cases, gate results).

---

## The "why" in one line

Every file exists so that: partial intakes are accepted, impossible vitals are rejected with
nothing stored, every priority has a reason + provenance (ML vs deterministic floor vs staff
override), every vitals change raises a "what changed" alert, and every action lands in an
append-only, hash-chained audit log — even when the LLM is down (DEGRADED MODE).
