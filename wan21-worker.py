#!/usr/bin/env python3
"""Wan 2.1 T2V 1.3B Worker.

Polls a job-manager API for pending text-to-video jobs, runs Wan 2.1 T2V
1.3B on an RTX 3060 via ComfyUI, uploads the result to Vercel Blob, and
reports completion. The 1.3B model is the smaller, faster Wan variant —
~5.6 GB on disk, fits comfortably on a 12 GB GPU with the T5 text encoder
co-resident, and renders an 81-frame (~5 s) 832x480 clip in roughly
6 minutes wall-clock.

Pairs with a larger 14B worker on a heavier GPU as the "small + fast" tier
of a heterogeneous two-GPU rig — see README for the dual-GPU architecture.

Pipeline:
  1. POST /api/videogen/register             (worker self-registers)
  2. GET  /api/videogen/pending              (poll loop, with heartbeat)
  3. POST http://localhost:8188/prompt       (submit ComfyUI workflow)
  4. Poll ComfyUI /history/{prompt_id}       (until done)
  5. GET  /view?filename=...                 (download the rendered mp4)
  6. PUT  https://blob.vercel-storage.com/...  (upload result)
  7. PATCH /api/videogen/{id}/complete       (report success or failure)

Manager contract:
  POST  /api/videogen/register      {type:'local', gpu:'3060', model:'wan21-t2v-1.3b'}
                                     -> {workerId}
  GET   /api/videogen/pending?workerId=X&model=wan21-t2v-1.3b
                                     -> {job:{id, stageData:{prompt, ...}}} | {job:null}
  POST  /api/videogen/heartbeat     {workerId}             (every 15s while busy)
  PATCH /api/videogen/{id}/complete
          success: {workerId, videoUrl}
          failure: {workerId, error}
  Output blob path: wan21-t2v/output/{jobId}.mp4

Header for all requests: x-videogen-secret: $VIDEOGEN_WORKER_SECRET

Required env:
  MANAGER_URL                  base URL of the job-manager API
  VIDEOGEN_WORKER_SECRET       shared secret sent on every request
  BLOB_READ_WRITE_TOKEN        Vercel Blob write token

Optional env:
  COMFYUI_URL                  ComfyUI base URL (default http://127.0.0.1:8188)
  WORKFLOW_PATH                path to the api-format workflow JSON
  POLL_INTERVAL                seconds between manager polls when idle (default 5)
  COMFY_POLL_INTERVAL          seconds between ComfyUI history polls (default 2)
  CUDA_VISIBLE_DEVICES         pin the worker to one GPU (default 1, the 3060)

Per-job stageData fields:
  prompt          (required) text-to-video prompt
  negativePrompt  (optional) overrides the workflow's default
  width           (optional) default 832
  height          (optional) default 480
  numFrames       (optional) default 81 (~5 s @ 16 fps)
  steps           (optional) default 30
  cfg             (optional) default 6.0
  seed            (optional) default random
"""

from __future__ import annotations

import json
import os
import random
import signal
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import requests

# ── Paths (overridable via env) ────────────────────────────────────────────

WORKFLOW_PATH = Path(os.environ.get(
    'WORKFLOW_PATH',
    str(Path(__file__).parent / 'workflows' / 'wan21_1.3b_t2v_api.json'),
))

COMFYUI_URL = os.environ.get('COMFYUI_URL', 'http://127.0.0.1:8188').rstrip('/')

# ── Logging ────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    ts = datetime.now().strftime('%H:%M:%S')
    print(f"[{ts}] {msg}", flush=True)

# ── ComfyUI primitives ─────────────────────────────────────────────────────

# A clip is 81 frames at 16 fps (~5 s). On the 3060 with bf16 weights the
# whole pipeline (T5 encode + 30 diffusion steps + VAE decode + mp4 mux)
# runs in ~6 minutes. We allow a 15-minute ceiling to absorb cold-start
# variance (first request after ComfyUI boot pays a one-time CUDA init).
JOB_TIMEOUT = 15 * 60
COMFY_POLL_INTERVAL = float(os.environ.get('COMFY_POLL_INTERVAL', '2'))
MAX_DOWNLOAD_SIZE = 200 * 1024 * 1024  # 200 MB — output mp4s are 5-15 MB


def load_workflow() -> dict:
    if not WORKFLOW_PATH.exists():
        raise FileNotFoundError(f"Workflow JSON missing at {WORKFLOW_PATH}")
    with open(WORKFLOW_PATH) as f:
        return json.load(f)


def build_workflow(stage: dict) -> dict:
    """Materialise the workflow template with this job's parameters.

    Returns a fresh copy each time so concurrent jobs (future) can't stomp
    on each other's prompts.
    """
    wf = load_workflow()

    prompt = (stage.get('prompt') or '').strip()
    if not prompt:
        raise ValueError("stageData.prompt is required and was empty")

    width = int(stage.get('width', 832))
    height = int(stage.get('height', 480))
    num_frames = int(stage.get('numFrames', 81))
    steps = int(stage.get('steps', 30))
    cfg = float(stage.get('cfg', 6.0))
    seed = int(stage.get('seed', random.randint(1, 2**31 - 1)))

    # Wan latent grid requires (num_frames - 1) to be a multiple of 4.
    # If we silently round here the user wouldn't know the clip length
    # changed; fail loudly instead.
    if (num_frames - 1) % 4 != 0:
        raise ValueError(f"numFrames must satisfy (N-1) % 4 == 0; got {num_frames}")
    if width % 8 or height % 8:
        raise ValueError(f"width/height must be divisible by 8; got {width}x{height}")

    wf['4']['inputs']['positive_prompt'] = prompt
    if stage.get('negativePrompt'):
        wf['4']['inputs']['negative_prompt'] = stage['negativePrompt']

    wf['5']['inputs']['width'] = width
    wf['5']['inputs']['height'] = height
    wf['5']['inputs']['num_frames'] = num_frames

    wf['6']['inputs']['steps'] = steps
    wf['6']['inputs']['cfg'] = cfg
    wf['6']['inputs']['seed'] = seed

    return wf


def comfy_submit(workflow: dict, client_id: str) -> str:
    resp = requests.post(
        f"{COMFYUI_URL}/prompt",
        json={"prompt": workflow, "client_id": client_id},
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"ComfyUI submit failed: {resp.status_code} {resp.text[:300]}")
    prompt_id = resp.json().get('prompt_id')
    if not prompt_id:
        raise RuntimeError(f"ComfyUI did not return a prompt_id: {resp.text[:300]}")
    return prompt_id


def comfy_wait(prompt_id: str, deadline: float) -> dict:
    """Poll /history/{id} until the prompt finishes; return its outputs dict."""
    while time.time() < deadline:
        try:
            resp = requests.get(f"{COMFYUI_URL}/history/{prompt_id}", timeout=10)
            if resp.status_code == 200:
                history = resp.json().get(prompt_id)
                if history:
                    status = history.get('status', {})
                    if status.get('completed') is True:
                        return history.get('outputs') or {}
                    if status.get('status_str') == 'error':
                        msgs = status.get('messages') or []
                        raise RuntimeError(f"ComfyUI prompt errored: {msgs!r}")
        except requests.RequestException as e:
            log(f"ComfyUI poll error: {e}")
        time.sleep(COMFY_POLL_INTERVAL)
    raise TimeoutError(f"ComfyUI prompt {prompt_id} did not finish before deadline")


def comfy_find_video(outputs: dict) -> tuple[str, str, str]:
    """Find the first mp4 in the workflow's outputs.

    VHS_VideoCombine emits its mp4 under either 'gifs' (historic) or
    'videos' (newer builds). Probe both so the worker survives a node
    update without code changes.
    """
    for node_id, node_out in outputs.items():
        for key in ('gifs', 'videos'):
            for entry in node_out.get(key, []) or []:
                fn = entry.get('filename')
                if fn and fn.lower().endswith('.mp4'):
                    return fn, entry.get('subfolder', ''), entry.get('type', 'output')
    raise RuntimeError(f"No mp4 in ComfyUI outputs: {list(outputs.keys())}")


def comfy_download(filename: str, subfolder: str, type_: str, dest: Path) -> None:
    params = {'filename': filename, 'subfolder': subfolder, 'type': type_}
    with requests.get(f"{COMFYUI_URL}/view", params=params, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        size = 0
        with open(dest, 'wb') as f:
            for chunk in resp.iter_content(8192):
                size += len(chunk)
                if size > MAX_DOWNLOAD_SIZE:
                    f.close()
                    dest.unlink(missing_ok=True)
                    raise ValueError("ComfyUI output exceeded 200 MB cap")
                f.write(chunk)
    log(f"Downloaded {filename} ({size / 1024 / 1024:.1f} MB)")


def generate_video(stage: dict, dest: Path) -> None:
    workflow = build_workflow(stage)
    client_id = str(uuid.uuid4())
    deadline = time.time() + JOB_TIMEOUT

    prompt_id = comfy_submit(workflow, client_id)
    log(f"ComfyUI prompt queued: {prompt_id}")

    outputs = comfy_wait(prompt_id, deadline)
    filename, subfolder, type_ = comfy_find_video(outputs)
    comfy_download(filename, subfolder, type_, dest)

# ── API mode ───────────────────────────────────────────────────────────────

running = True
worker_id: str | None = None
_heartbeat_stop = threading.Event()


def _heartbeat_loop(manager_url: str, headers: dict) -> None:
    while not _heartbeat_stop.is_set():
        try:
            requests.post(
                f"{manager_url}/api/videogen/heartbeat",
                headers=headers,
                json={"workerId": worker_id},
                timeout=10,
            )
        except Exception:
            pass
        _heartbeat_stop.wait(15)


def start_heartbeat(manager_url: str, headers: dict) -> threading.Thread:
    _heartbeat_stop.clear()
    t = threading.Thread(target=_heartbeat_loop, args=(manager_url, headers), daemon=True)
    t.start()
    return t


def stop_heartbeat(t: threading.Thread) -> None:
    _heartbeat_stop.set()
    t.join(timeout=5)


def register(manager_url: str, headers: dict) -> str:
    """Retry-until-success registration.

    The manager's endpoint for this model name might not exist on first
    boot; backing off cleanly avoids burning the systemd restart counter.
    """
    global worker_id
    delay = 5
    while running:
        try:
            resp = requests.post(
                f"{manager_url}/api/videogen/register",
                headers=headers,
                json={"type": "local", "gpu": "3060", "model": "wan21-t2v-1.3b"},
                timeout=10,
            )
            if resp.status_code == 200:
                worker_id = resp.json()["workerId"]
                log(f"Registered as worker {worker_id}")
                return worker_id
            log(f"Register failed: HTTP {resp.status_code} {resp.text[:120]} — retry in {delay}s")
        except Exception as e:
            log(f"Register failed: {e.__class__.__name__} — retry in {delay}s")
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise SystemExit(0)


def poll_for_job(manager_url: str, headers: dict) -> dict | None:
    try:
        resp = requests.get(
            f"{manager_url}/api/videogen/pending",
            headers=headers,
            params={"workerId": worker_id, "model": "wan21-t2v-1.3b"},
            timeout=10,
        )
        if resp.status_code != 200:
            log(f"Poll error: HTTP {resp.status_code}")
            return None
        return resp.json().get('job')
    except Exception as e:
        log(f"Poll error: {e}")
        return None


def upload_result(file_path: Path, job_id: str, blob_token: str) -> str:
    blob_name = f"wan21-t2v/output/{job_id}.mp4"
    with open(file_path, 'rb') as f:
        resp = requests.put(
            f"https://blob.vercel-storage.com/{blob_name}",
            headers={
                "Authorization": f"Bearer {blob_token}",
                "x-content-type": "video/mp4",
                "x-cache-control-max-age": "31536000",
            },
            data=f,
            timeout=120,
        )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Blob upload failed: {resp.status_code} {resp.text[:200]}")
    url = resp.json().get("url", "")
    log(f"Uploaded result ({file_path.stat().st_size / 1024 / 1024:.1f} MB) -> {url}")
    return url


def report_completion(
    manager_url: str,
    headers: dict,
    job_id: str,
    result_url: str | None = None,
    error: str | None = None,
) -> None:
    """3-retry exponential backoff — orphaned blobs are worse than slow reports."""
    if result_url:
        body = {"workerId": worker_id, "videoUrl": result_url}
    else:
        body = {"workerId": worker_id, "error": error or "Unknown error"}

    for attempt in range(3):
        try:
            resp = requests.patch(
                f"{manager_url}/api/videogen/{job_id}/complete",
                headers=headers,
                json=body,
                timeout=15,
            )
            if resp.status_code == 200:
                return
            log(f"report_completion attempt {attempt + 1}/3 failed: HTTP {resp.status_code} {resp.text[:200]}")
        except Exception as e:
            log(f"report_completion attempt {attempt + 1}/3 failed: {e}")
        if attempt < 2:
            time.sleep(2 ** attempt)
    log(f"ERROR: report_completion FAILED after 3 attempts for job {job_id}. URL: {result_url or 'N/A'}")


def process_job(job: dict, manager_url: str, headers: dict, blob_token: str) -> None:
    job_id = job["id"]
    stage = job.get("stageData") or {}

    start = time.time()
    tmp_dir = Path('/tmp') / f"wan21_{job_id}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    final = tmp_dir / 'output.mp4'

    try:
        log(f"Generating job {job_id} — {stage.get('numFrames', 81)} frames @ "
            f"{stage.get('width', 832)}x{stage.get('height', 480)}")
        generate_video(stage, final)

        if not final.exists() or final.stat().st_size == 0:
            raise RuntimeError("Output mp4 missing or empty after generation")

        if time.time() - start > JOB_TIMEOUT:
            raise TimeoutError(f"Job exceeded {JOB_TIMEOUT // 60}min before upload")

        result_url = upload_result(final, job_id, blob_token)
        report_completion(manager_url, headers, job_id, result_url=result_url)

        elapsed = time.time() - start
        log(f"Job {job_id} completed in {elapsed:.1f}s")

    except Exception as e:
        elapsed = time.time() - start
        log(f"Job {job_id} failed after {elapsed:.1f}s: {e}")
        report_completion(manager_url, headers, job_id, error=str(e))
    finally:
        try:
            for f in tmp_dir.glob('*'):
                f.unlink(missing_ok=True)
            tmp_dir.rmdir()
        except OSError:
            pass


def _handle_signal(signum, _frame):
    global running
    log(f"Received signal {signum}, will exit after current job")
    running = False


def comfy_health_check() -> bool:
    try:
        resp = requests.get(f"{COMFYUI_URL}/system_stats", timeout=5)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def main() -> int:
    manager_url = os.environ.get('MANAGER_URL', 'http://localhost:3000')
    try:
        secret = os.environ['VIDEOGEN_WORKER_SECRET']
        blob_token = os.environ['BLOB_READ_WRITE_TOKEN']
    except KeyError as e:
        log(f"ERROR: missing env var {e}. Source your .env file first.")
        return 2
    poll_interval = int(os.environ.get('POLL_INTERVAL', '5'))

    headers = {
        'x-videogen-secret': secret,
        'Content-Type': 'application/json',
    }

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    if not WORKFLOW_PATH.exists():
        log(f"ERROR: workflow missing at {WORKFLOW_PATH}")
        return 2
    if not comfy_health_check():
        log(f"WARNING: ComfyUI not reachable at {COMFYUI_URL} — will keep trying once jobs arrive")

    register(manager_url, headers)

    log("Wan 2.1 T2V 1.3B Worker starting")
    log(f"  Manager:  {manager_url}")
    log(f"  ComfyUI:  {COMFYUI_URL}")
    log(f"  Workflow: {WORKFLOW_PATH}")
    log(f"  GPU:      cuda:{os.environ.get('CUDA_VISIBLE_DEVICES', '?')} (intended: RTX 3060)")
    log(f"  Poll:     every {poll_interval}s")
    log("Polling for jobs...\n")

    idle_count = 0
    while running:
        job = poll_for_job(manager_url, headers)
        if job:
            idle_count = 0
            hb = start_heartbeat(manager_url, headers)
            try:
                process_job(job, manager_url, headers, blob_token)
            finally:
                stop_heartbeat(hb)
        else:
            idle_count += 1
            if idle_count and idle_count % max(1, 60 // poll_interval) == 0:
                log("Idle — waiting for jobs...")
        time.sleep(poll_interval)

    log("Worker stopped.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
