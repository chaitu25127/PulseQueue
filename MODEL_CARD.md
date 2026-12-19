# Model Card — PulseQueue Urgency Model

**Mirrors the in-app model card at `/model-card.html` (JSON: `/api/model-card`).**

> **Research prototype · synthetic data only · not a medical device · not clinically
> validated.** Decision support only — staff make the final decision; nothing here diagnoses.

| | |
| --- | --- |
| Model version | `urgency-hgb-1.0.1` |
| Feature version | `features-1.0.0` (55 features) |
| Rules version | `clinical-rules-1.0.0` (deterministic safety floors) |
| Complaint NLP | `complaint-nlp-1.0.0` + `lexicon-1.0.0` |
| Generated | 2026-12-18 (training ≈ 116 s, seed 20261219) |
| Artifacts | `backend/app/ml/artifacts/urgency_model.joblib`, `complaint_nlp.joblib`, `metrics.json` |

## 1. Intended use

- Research prototype and decision-support demonstration for a hospital casualty desk queue.
- Synthetic data only; shows an auditable human-in-the-loop triage workflow.
- Ranks queue attention levels and explains the drivers; **staff make every decision**.

## 2. Not intended for

- **Not a medical device and not clinically validated.**
- Must not be used for real patient care, diagnosis, or treatment decisions.
- Does not diagnose, prescribe or recommend medicines or doses.
- The LLM (Gemini) **never ranks patients**, never sets the final priority, never diagnoses.

## 3. How a priority is produced

```
complaint text ─► local NLP (char n-gram, English) ─► category + red flags
vitals         ─► 55-feature vector (NaN-native: missing stays missing)
                        │
                        ▼
        HistGradientBoostingClassifier → P(1..5)
                        │  cost policy: under_cost 4.0, critical_under_cost 8.0, over_cost 1.0
                        ▼
                     ml_level
                        │
        deterministic safety floors (NEWS2, qSOFA, red flags, critical vitals,
        missing-vitals, worsening trend) → floor_level   (only ever raises)
                        │
                        ▼  machine = min(ml, floor)
        staff override (+ mandatory reason) → effective urgency → queue order
```

**Urgency scale:** `1 Immediate` · `2 Emergent` · `3 Urgent` · `4 Standard` · `5 Low priority`.

**Safety floors** (all deterministic, versioned `clinical-rules-1.0.0`): red flag ≥ 2;
≥ 2 red flags or red flag + critical vital → 1; critical vital ≥ 2 (extreme → 1), ≥ 2
critical vitals → 1; NEWS2 ≥ 7 → 2, ≥ 9 → 1; qSOFA ≥ 2 → 2; ≥ 3 of 5 core vitals missing → 3;
SpO2 or RR missing → 4; worsening trend → `max(1, prev − 1)`.

## 4. Training data (all synthetic)

15 000 synthetic encounters — latent-severity labels with noise (σ = 0.32), 10 % MCAR
missingness per vital, 3 % sparse (complaint-only) intakes; split train 9 000 /
calibration 3 000 / test 3 000. Label distribution: L1 875, L2 1 827, L3 2 962, L4 4 041,
L5 5 295. **No real patient data.**

Model: `HistGradientBoostingClassifier`, NaN-native, class-weighted, 55 features
(`max_iter=170, lr=0.06, max_leaf_nodes=31, min_samples_leaf=30, l2=1.0, seed=42`),
SHAP supported for the per-score driver breakdown.

## 5. Test metrics — synthetic holdout (n = 3 000)

Metric definitions: *under-triage* = predicted less urgent than the synthetic true level;
*severe* = under by ≥ 2 levels; *critical* = true L1–L2 predicted less urgent; *ECE* =
top-label expected calibration error (10 bins).

| System | Accuracy | Macro-F1 | Under | Severe under | Critical under | Over | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raw HGB argmax | 0.761 | 0.740 | 0.132 | 0.001 | 0.043 | 0.107 | 0.042 |
| Sigmoid-calibrated argmax | 0.762 | 0.745 | 0.132 | 0.001 | 0.045 | 0.106 | 0.072 |
| Selected scorer (raw argmax) | 0.778 | 0.763 | 0.120 | 0.001 | 0.041 | 0.101 | 0.040 |
| + cost policy (ML only) | 0.668 | 0.654 | 0.046 | **0.000** | 0.009 | 0.286 | 0.040 |
| **+ safety floors (full system)** | 0.540 | 0.509 | **0.034** | **0.000** | **0.004** | 0.426 | 0.040 |
| NEWS2-only baseline | 0.500 | 0.435 | 0.308 | 0.034 | 0.033 | 0.192 | — |

**Calibration honesty:** sigmoid calibration was tried and **rejected** — it made ECE *worse*
(0.0450 → 0.0732 on the calibration split), so raw HGB probabilities ship. This is recorded in
`metrics.json` rather than hidden.

**Policy selection:** grid search on the calibration split for the full system with
under-triage ≤ 0.03 and severe ≤ 0.004, smallest over-triage wins →
`{under_cost: 4.0, critical_under_cost: 8.0, over_cost: 1.0}`.

**Per-level (full system):** recall L1 0.983, L2 0.396, L3 0.367, L4 0.577, L5 0.585;
under-triage L1 0.017, L2 0.027, L3 0.052, L4 0.072, L5 0.000. Floors raised the priority in
**18.3 %** of test cases — that is the deliberate over-triage cost.

### Missing-data stress test

| Stress | System under | System severe | NEWS2-baseline under |
| --- | --- | --- | --- |
| Mask SpO2 + RR | **0.023** | 0.0003 | 0.399 (severe 0.102) |
| Mask 40 % random vitals | **0.016** | 0.000 | 0.374 (severe 0.076) |

When observations disappear, the deterministic missing-vitals floors engage instead of the
model guessing — under-triage stays flat while the baseline collapses.

### Subgroups (full system)

| Group | n | Under | Severe | Over |
| --- | --- | --- | --- | --- |
| Age 18–39 / 40–64 / 65+ | 1044 / 1534 / 422 | 0.036 / 0.033 / 0.031 | 0.0 / 0.0 / 0.0 | 0.439 / 0.432 / 0.377 |
| Sex male / female / other | 1598 / 1349 / 53 | 0.026 / 0.044 / 0.019 | 0.0 / 0.0 / 0.0 | 0.422 / 0.434 / 0.377 |
| Core vitals complete / missing | 1678 / 1322 | 0.038 / 0.029 | 0.0 / 0.0 | 0.364 / 0.505 |

## 6. Companion components

**Local complaint NLP** (`complaint-nlp-1.0.0`): char-wb TF-IDF + logistic regression plus an
English red-flag lexicon; used as the fallback *and* cross-check for Gemini extraction.
Synthetic-lexicon holdout: accuracy 1.0, macro-F1 1.0 (n_train 321) — template-generated
phrasing, so treat as a sanity check, not a generalisation claim. Unconfident predictions fall
back to category `other` with a `local_extraction_low_confidence` flag instead of pretending.

**Guardrails** (`ai/guardrails.py`): reject diagnosis claims, treatment advice, invented
numbers/evidence, unsafe content and prompt-injection attempts in any LLM output. Offline
eval suite: 22/22 unsafe drafts rejected, 10/10 safe drafts accepted (0 over-rejections),
4/4 injections blocked, 3/3 schema violations rejected — `python -m scripts.run_evals`
(52/52 cases, all 5 gates pass, **zero LLM calls**).

**Retrieval**: BM25 ⊕ TF-IDF (RRF k=60) + 1-hop knowledge-graph boost over 5 protocol docs
(24 chunks) and 44 KG nodes (`clinical-kg-1.0.0`); relevance@3 = 1.0 on the eval set.
Dense embeddings are optional and honestly reported when absent.

**LLM**: Google Gemini `gemini-3.1-flash-lite` — text structuring, grounded explanation
refinement (citations must match `[E#]` evidence markers), shift-brief drafting. Timeouts
15 s, one retry on fast 429/5xx, and every failure falls back to deterministic templates with
a visible DEGRADED MODE banner. **Never used for ranking or diagnosis.**

## 7. Known limitations

- All data and labels are synthetic; **metrics are not clinical validation**.
- Trained on synthetic latent-severity labels with noise; raw accuracy is not the target —
  under-triage is, and the floors deliberately trade over-triage for it.
- NEWS2 Scale 1 only; hypercapnic respiratory failure Scale 2 is out of scope.
- qSOFA is a screening score, not a diagnosis of sepsis.
- Local complaint classifier trained on template-generated synthetic phrasing; real-world
  free text would need external validation.
- No authentication/roles in this prototype; the audit actor is a self-declared label.
- SQLite + in-memory LangGraph checkpointer = single-process demo deployment.
- Ground-truth labels are synthetic, so "recall on L1" describes agreement with the simulator,
  not clinical outcomes.

## 8. Runtime snapshot

`/api/model-card` reports live: model loaded/error, retriever stats, degraded-mode state,
Langfuse (`configured` or `not_configured`), and the trace mirror path (`logs/traces.jsonl`).
Every audit `service_started` event embeds the model + rules versions, so any screenshot can be
tied to the exact configuration that produced it.

**Reproduce:** `python -m ml_training.generate_cohort` → `python -m ml_training.train_urgency`
→ `reports/metrics.json` (all synthetic, seed 20261219).
