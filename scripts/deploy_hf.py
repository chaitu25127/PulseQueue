"""Deploy PulseQueue to a free public Hugging Face Docker Space.

Usage (from the repo root):
    python scripts/deploy_hf.py                 # deploy as <your-hf-username>/PulseQueue
    python scripts/deploy_hf.py --name pulsequeue --timeout 900

What it does
------------
1. Stages ONLY git-tracked files (so `.env`, local DB files, logs and caches are
   never uploaded) into a temp folder.
2. Prepends the Hugging Face Space metadata block to the staged README.md
   (the GitHub README stays clean).
3. Creates/updates the public Docker Space, sets `GEMINI_API_KEY` as a Space
   secret (read from the environment or the local `.env`), and uploads the files.
4. Waits for the Space to reach RUNNING and smoke-tests the live URL.

Requirements: `huggingface_hub` + `hf auth login` (or HF_TOKEN env var) with
write access, and a git checkout. The key is sent only to the Space's secret
store — it is never written into the uploaded files.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SPACE_FRONT_MATTER = """---
title: PulseQueue — AI Triage Co-Pilot
emoji: 🚑
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: AI triage co-pilot for casualty queues (synthetic)
---

"""


def read_dotenv_key(name: str) -> str:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return ""
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def tracked_files() -> list[str]:
    out = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z"])
    return [p for p in out.decode("utf-8").split("\0") if p]


def stage_files(stage: Path) -> int:
    files = tracked_files()
    if "README.md" not in files:
        raise SystemExit("README.md is not tracked; nothing to deploy.")
    for rel in files:
        src = ROOT / rel
        if not src.exists():
            continue
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    readme = stage / "README.md"
    if not readme.read_text(encoding="utf-8").startswith("---\n"):
        readme.write_text(
            SPACE_FRONT_MATTER + readme.read_text(encoding="utf-8"), encoding="utf-8"
        )
    return len(files)


def http_json(url: str, timeout: float = 30.0):
    req = urllib.request.Request(url, headers={"User-Agent": "PulseQueue-deploy/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def smoke(base_url: str) -> bool:
    ok = True
    checks = [
        ("/healthz", lambda d: d.get("status") == "ok"),
        ("/api/health", lambda d: d.get("status") == "ok" and d.get("model", {}).get("loaded") is True),
        ("/api/queue", lambda d: isinstance(d.get("queue"), list)),
        ("/api/audit/verify", lambda d: d.get("ok") is True),
    ]
    for path, predicate in checks:
        try:
            status, data = http_json(base_url + path)
            passed = status == 200 and predicate(data)
            extra = ""
            if path == "/api/health":
                extra = f" (patients={data['database']['counts'].get('patients')}, degraded={data['mode'].get('degraded')}, reasons={data['mode'].get('reasons')})"
            if path == "/api/queue":
                extra = f" (items={len(data.get('queue', []))})"
            if path == "/api/audit/verify":
                extra = f" (entries={data.get('entries')})"
            print(f"  [{'PASS' if passed else 'FAIL'}] GET {path} -> {status}{extra}")
            ok = ok and passed
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] GET {path} -> {exc}")
            ok = False
    for path in ("/", "/model-card.html", "/styles.css", "/app.js"):
        try:
            req = urllib.request.Request(base_url + path, headers={"User-Agent": "PulseQueue-deploy/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                passed = resp.status == 200
            print(f"  [{'PASS' if passed else 'FAIL'}] GET {path} -> {resp.status}")
            ok = ok and passed
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] GET {path} -> {exc}")
            ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Deploy PulseQueue to Hugging Face Spaces")
    ap.add_argument("--name", default="PulseQueue", help="Space name (default: PulseQueue)")
    ap.add_argument("--timeout", type=int, default=900, help="Seconds to wait for RUNNING")
    ap.add_argument("--no-smoke", action="store_true", help="Skip the live smoke test")
    args = ap.parse_args()

    try:
        from huggingface_hub import HfApi, get_token
    except ImportError:
        print("huggingface_hub is required for deployment: pip install huggingface_hub", file=sys.stderr)
        return 2

    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        print("Not logged in to Hugging Face. Run `hf auth login` or set HF_TOKEN.", file=sys.stderr)
        return 2

    api = HfApi(token=token)
    who = api.whoami()
    user = who["name"]
    repo_id = f"{user}/{args.name}"
    print(f"Deploying to Hugging Face Space: {repo_id}")

    with tempfile.TemporaryDirectory(prefix="pq-hf-") as tmp:
        stage = Path(tmp) / "space"
        stage.mkdir()
        n_files = stage_files(stage)
        print(f"Staged {n_files} git-tracked files (no .env / DB / logs)")

        try:
            api.create_repo(
                repo_id=repo_id, repo_type="space", space_sdk="docker", private=False, exist_ok=True
            )
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "402" in msg or "Payment Required" in msg or "PRO subscription" in msg:
                print(
                    "Hugging Face refused to create a Docker Space: Docker Spaces on free "
                    "cpu-basic now require a PRO subscription (HTTP 402).\n"
                    "Use the Render blueprint (render.yaml, see README) or another Docker host.",
                    file=sys.stderr,
                )
                return 1
            raise

        gemini_key = os.environ.get("GEMINI_API_KEY") or read_dotenv_key("GEMINI_API_KEY")
        if gemini_key:
            api.add_space_secret(repo_id=repo_id, key="GEMINI_API_KEY", value=gemini_key)
            print("GEMINI_API_KEY set as a Space secret (value not printed)")
        else:
            print("No GEMINI_API_KEY found — the Space will run in DEGRADED MODE (local NLP + templates)")

        api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy PulseQueue live demo",
        )
        print("Files uploaded")

    info = api.space_info(repo_id)
    host = getattr(info, "host", None) or f"{user.lower()}-{args.name.lower()}.hf.space"
    url = f"https://{host}"
    print(f"Space URL: {url}")
    print(f"Waiting up to {args.timeout}s for the Space to finish building ...")

    stage = "UNKNOWN"
    deadline = time.time() + args.timeout
    while time.time() < deadline:
        info = api.space_info(repo_id)
        stage = getattr(info.runtime, "stage", "UNKNOWN") if info.runtime else "UNKNOWN"
        print(f"  runtime stage: {stage}")
        if stage == "RUNNING":
            break
        if stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "PAUSED"}:
            print(f"Space entered {stage}. Fetch logs with: hf spaces logs {repo_id}", file=sys.stderr)
            return 1
        time.sleep(10)
    else:
        print(f"Timed out waiting for RUNNING (last stage: {stage}).", file=sys.stderr)
        return 1

    if args.no_smoke:
        return 0

    print("Smoke-testing the live demo ...")
    for attempt in range(1, 13):
        try:
            if smoke(url):
                print(f"Live demo is up: {url}")
                return 0
        except Exception as exc:  # noqa: BLE001
            print(f"  smoke attempt {attempt} failed: {exc}")
        time.sleep(5)
    print("Space is RUNNING but the smoke test failed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
