# Submission Checklist — PulseQueue (EPOCH ZERO, PS 2.4)

**Deadline: 19 Dec 2026, 2:00 PM.** Dual submission required (Google Form **and** MLH
Portal). Work through this list top to bottom.

## 0. Security (do this first)

- [ ] **Rotate the Gemini API key** — it was pasted into chat during setup. Generate a new key
      in Google AI Studio, delete the old one, update `.env` only.
- [ ] Confirm `.env` is **not** in the repo (`git status` must not list it; `.gitignore` covers it).
- [ ] Confirm no key/secret appears in code, docs, screenshots, traces (`logs/traces.jsonl`) or
      the video. Search the repo for `AIza` before pushing.

## 1. Pre-flight verification (fresh clone mindset)

```powershell
python -m pytest -q            # expect: 130 passed (~27 s)
python -m scripts.run_evals    # expect: 52/52, all gates PASS → reports/eval_report.json
node --check frontend/app.js   # expect: silent (Node optional)
uvicorn backend.app.main:app --port 8000   # board loads at http://localhost:8000
```

- [ ] Board boots with 8 synthetic patients, DEGRADED/healthy banner correct.
- [ ] `python scripts/smoke_gemini.py` passes 3/3 with the **new** key (live Gemini path).

## 2. GitHub repo (public — required at submission)

- [ ] `git init` → add all → commit.
- [ ] Create a **public** GitHub repo and push.
- [ ] README renders (hero, honest metrics table, ASCII architecture, quick start, disclaimer).
- [ ] License added (MIT recommended — MLH expects an open-source license).
- [ ] `.env`, `data/pulsequeue.db*`, `logs/` excluded; `data/seed/`, `data/eval/`,
      `backend/app/ml/artifacts/`, `reports/`, `tests/` included.
- [ ] Repo description + topics (`fastapi`, `triage`, `langgraph`, `gemini`, `hackathon`).

## 3. Deployed link (highly recommended)

```powershell
docker build -t pulsequeue .
docker run --rm -p 7860:7860 -e GEMINI_API_KEY=<new key> -e SEED_ON_START=true pulsequeue
```

- [ ] **Render (recommended, free plan):** open
      https://render.com/deploy?repo=https://github.com/chaitu25127/PulseQueue → sign in with
      GitHub → paste `GEMINI_API_KEY` (optional; blank = DEGRADED MODE demo) → Deploy.
      `render.yaml` already sets the Docker runtime, `/healthz` check, `DEMO_MODE=true`.
      First request after 15 min idle takes ~30–60 s to wake; DB is ephemeral and re-seeds.
- [ ] Or Hugging Face Spaces → new **Docker** Space → push this repo → add `GEMINI_API_KEY`
      under Secrets. **Requires HF PRO** for Docker Spaces on cpu-basic; `python
      scripts/deploy_hf.py` does the whole flow when you have PRO.
- [ ] Verify live URL: board loads, intake works, surge runs, audit verifies
      (`/healthz`, `/api/health`, `/api/queue`, `/api/audit/verify`).

## 4. Demo video (2–3 min)

- [ ] Follow [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) shot list (10 beats, ~3 min).
- [ ] Shows all five PS bullets + surge + degraded mode + audit verify.
- [ ] First and last frames carry the disclaimer: *synthetic data, research prototype, not a
      medical device, staff make every decision*.
- [ ] No API key, no `.env`, no real patient data anywhere in frame.
- [ ] Upload (YouTube unlisted or Drive link) and paste the link in both submissions.

## 5. Dual submission

- [ ] **Google Form** (hackathon form): team details, problem statement 2.4, GitHub link,
      deployed link, video link, short description + honest metrics blurb.
- [ ] **MLH Portal**: project name *PulseQueue — AI Triage Co-Pilot*, same links, tracks/tech
      (FastAPI, LangGraph, Gemini, scikit-learn), member contributions.
- [ ] Double-check both submissions reference the **same** repo/video links before 2:00 PM.

## 6. Suggested copy for the forms

> PulseQueue is an AI triage co-pilot for a mass-casualty hour: partial intake is accepted,
> impossible vitals are rejected, the queue ranks patients 1–5 with a one-line reason, new
> readings re-score with an explicit "what changed" alert, and staff overrides require a
> mandatory reason into an immutable hash-chained audit log. Ranking is ML (HistGB, 55
> features) + NEWS2/qSOFA + deterministic safety floors — Gemini structures complaint text and
> refines grounded explanations but never ranks or diagnoses, and its failure drops the app
> into a visible DEGRADED MODE with local fallbacks. On a 3,000-case synthetic holdout the
> full system runs 3.4 % under-triage / 0.0 % severe vs 30.8 % for NEWS2 alone, at the
> deliberate cost of 42.6 % over-triage; 130 tests + 52/52 offline evals pass. Synthetic data
> only — not a medical device, staff make every decision.

## 7. After submission

- [ ] Rotate the Gemini key **again** if it was ever shown on screen.
- [ ] Leave the repo public; keep `.env` local only.
