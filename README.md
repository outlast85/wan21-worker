# Wan 2.1 T2V 1.3B Worker

A small, fast, production-shaped Python worker that polls a job-manager API
for text-to-video jobs, runs **Wan 2.1 T2V 1.3B** through a local ComfyUI
instance on an **RTX 3060 (12 GB)**, and uploads the result to Vercel Blob.

The 1.3B model is the small Wan variant — about 5.6 GB on disk in bf16,
about 3 GB resident at inference. On the 3060 it renders an 81-frame
(~5 s @ 16 fps) 832×480 clip in **~6 minutes wall-clock** end-to-end
(T5 encode + 30 diffusion steps + VAE decode + mp4 mux), with the 12 GB
budget never coming under pressure.

- Single GPU per worker (RTX 3060, 12 GB Ampere)
- ComfyUI HTTP-API backend (no persistent in-process model state)
- Resilient against manager outages: retry-until-success registration,
  background heartbeat, exponential-backoff completion reports
- Heterogeneous dual-GPU friendly — designed to live alongside a
  heavier worker on a bigger card (see the architecture section)

---

## Why the 1.3B on the 3060 — right-sized inference

The instinct on a multi-GPU workstation is to push every job to the biggest
card. That instinct is wrong for small models. Wan 2.1 1.3B on a 3060 isn't
a compromise — it's the configuration the model was built for, and parking
it there frees the heavier GPU for jobs that actually need it.

### The sizing math

| Component                  | bf16 size | Where it lives during inference |
| -------------------------- | --------- | ------------------------------- |
| Wan 2.1 1.3B DiT            | ~2.7 GB   | GPU (main_device)               |
| UMT5-XXL T5 text encoder    | ~5.3 GB   | GPU during encode, offloaded after |
| Wan 2.1 VAE                 | ~0.5 GB   | GPU during decode               |
| Activations (832×480, 81f)  | ~2–3 GB   | GPU                             |

Peak co-residency is the DiT + activations + a small reserved buffer —
roughly 6–7 GB out of the 3060's 12 GB. The T5 encoder spikes briefly
during prompt encoding and then offloads back to CPU before sampling
starts (the workflow sets `force_offload: true`). No quantization,
no GGUF, no block-swap juggling. The model just fits.

The 12 GB headroom matters most when:
- A prompt drifts longer than expected and T5 activations grow.
- Driver updates change allocator behavior (Ampere drivers are stable
  but Blackwell has shipped regressions; the same headroom logic applies).
- A future request raises resolution or frame count (the worker validates
  `(frames - 1) % 4 == 0` and `width/height % 8 == 0` but doesn't gate
  on size).

### Why not run it on the bigger GPU anyway

Two reasons: utilization and isolation.

**Utilization.** If your 5090 or 4090 is the only inference host, every
small T2V request blocks the queue for the next 14B/22B job. With Wan 1.3B
parked on the 3060 you get:

- ~6 min Wan 1.3B clips on the 3060 →
  the heavy GPU stays free for 14B-class jobs that *need* its 24–32 GB.
- Concurrent jobs land on whichever GPU is free, not queued behind each other.

**Isolation.** A bad prompt, a CUDA OOM, or a corrupt input takes down only
one worker. The other GPU keeps serving. The systemd unit auto-restarts the
failed worker without touching the healthy one.

---

## Heterogeneous dual-GPU architecture

This worker is one half of a deliberate two-tier rig:

```
┌─────────────────────────────────────────────────────────────────┐
│ Workstation                                                     │
│                                                                 │
│  ┌─────────────────────┐         ┌─────────────────────┐        │
│  │  RTX 5090 / 32 GB   │         │  RTX 3060 / 12 GB   │        │
│  │  CUDA_VISIBLE=0     │         │  CUDA_VISIBLE=1     │        │
│  ├─────────────────────┤         ├─────────────────────┤        │
│  │  Heavy worker:      │         │  THIS WORKER:       │        │
│  │  Wan 2.2 14B I2V    │         │  Wan 2.1 T2V 1.3B   │        │
│  │  / LTX-22B / etc.   │         │                     │        │
│  │  ~8 min per clip    │         │  ~6 min per clip    │        │
│  └──────────┬──────────┘         └──────────┬──────────┘        │
│             │                               │                   │
│             ▼                               ▼                   │
│  ┌──────────────────────┐        ┌──────────────────────┐       │
│  │  ComfyUI on :8188    │        │  ComfyUI on :8189    │       │
│  │  --cuda-device 0     │        │  --cuda-device 1     │       │
│  └──────────────────────┘        └──────────────────────┘       │
└─────────────────────────────────────────────────────────────────┘
                 │                              │
                 │   poll/register/heartbeat    │
                 ▼                              ▼
              ┌──────────────────────────────────────┐
              │     Job Manager API (remote)         │
              │     routes by `model` field          │
              └──────────────────────────────────────┘
```

The manager hands `model=wan21-t2v-1.3b` jobs to this worker and
`model=wan22-i2v-14b` jobs to the bigger worker. They never collide for
the GPU because each is pinned via `CUDA_VISIBLE_DEVICES` and talks to
its own ComfyUI instance bound to one device.

The two workers are otherwise identical: same poll/heartbeat/upload
contract, same blob-storage output path scheme (different prefix), same
systemd shape. **One worker per (model × GPU) pair** is the unit of scale.

### Why two ComfyUI processes instead of one

ComfyUI's `--cuda-device` flag is process-global. A single ComfyUI
process can't multiplex across GPUs. Two processes is the supported
pattern — and it has a side benefit: a kernel-level CUDA crash in one
process leaves the other untouched.

---

## The production worker pattern (poll · claim · heartbeat · retry · upload)

All five workers in this rig share a small set of resilience features.
This worker implements the same set the SeedVR2 upscaler does — the
pattern has been load-bearing in production.

### Retry-until-success registration

The manager's endpoint for a new model name might not exist when the
worker first boots (the manager could be redeploying, the model field
might still be rolling out). Crashing on register would burn the systemd
restart counter and trigger an alarm for a routine deploy ordering.

Instead the worker logs the failure, sleeps with exponential backoff up
to 60 s, and tries again. The systemd unit stays `active (running)` the
whole time, and the worker self-heals the moment the manager is back.

### Background heartbeat thread

`POST /api/videogen/heartbeat` fires every 15 s while a job is in flight.
The manager uses heartbeats to decide whether a worker is alive; without
them, a 6-minute clip generation would look like a stuck worker by minute
5 and the job would be re-queued onto another GPU — wasting both.

The heartbeat thread is a `daemon=True` thread keyed off a
`threading.Event`. It starts when a job is picked up, stops the moment
the worker either completes or errors out.

### Job-level timeout

`generate_video()` carries a 15-minute deadline. The ceiling sits
~2.5× over the median wall-clock so a slow run still completes, but a
hung ComfyUI prompt fails fast instead of disappearing into a 6-hour
zombie state. The deadline also bounds the time the manager spends
flagging the worker as stuck.

### 3-retry completion report

The single worst failure mode in this system is the silent variant: the
upload succeeds, the blob URL is written, and the final
`PATCH /complete` PATCH gets lost. The blob is orphaned, the user sees a
"still rendering" UI forever, and the GPU minute is unrecoverable.

The worker retries `report_completion` three times with exponential
backoff (1 s, 2 s) before logging it as a hard failure. The hard
failure is an `ERROR:` line including the result URL — recoverable by
hand if it ever fires.

### Pre-flight checks

The worker refuses to start if the workflow JSON or required env vars
are missing. ComfyUI reachability is a soft check (warns, doesn't
abort) so the worker can come up before ComfyUI does.

### Output download guard

ComfyUI's `/view` endpoint streams arbitrary files. The worker caps
incoming downloads at 200 MB (output mp4s are typically 5–15 MB) so a
misbehaving workflow can't fill the disk.

---

## Manager API contract

| Method | Path                                                | Body / Params                              | Response                                              |
| ------ | --------------------------------------------------- | ------------------------------------------ | ----------------------------------------------------- |
| POST   | `/api/videogen/register`                            | `{type, gpu, model}`                       | `{workerId}`                                          |
| GET    | `/api/videogen/pending?workerId=X&model=wan21-t2v-1.3b` | —                                      | `{job:{id, stageData:{prompt, ...}}}` or `{job:null}` |
| POST   | `/api/videogen/heartbeat`                           | `{workerId}`                               | 200 OK                                                |
| PATCH  | `/api/videogen/{id}/complete`                       | `{workerId, videoUrl}` or `{workerId, error}` | 200 OK                                              |

All requests carry `x-videogen-secret: <shared secret>`.

Result blob path: `wan21-t2v/output/{jobId}.mp4`, uploaded via
`PUT https://blob.vercel-storage.com/wan21-t2v/output/{jobId}.mp4`
with `Authorization: Bearer <BLOB_READ_WRITE_TOKEN>`.

### Job payload fields

The worker reads these out of `job.stageData`:

| Field            | Required | Default | Notes                                       |
| ---------------- | -------- | ------- | ------------------------------------------- |
| `prompt`         | ✔︎       | —       | The positive prompt.                        |
| `negativePrompt` |          | (built-in low-quality blocklist) | Overrides the workflow's default if set.    |
| `width`          |          | 832     | Must be `% 8 == 0`.                         |
| `height`         |          | 480     | Must be `% 8 == 0`.                         |
| `numFrames`      |          | 81      | Must satisfy `(N - 1) % 4 == 0`.            |
| `steps`          |          | 30      | Diffusion steps.                            |
| `cfg`            |          | 6.0     | Classifier-free guidance scale.             |
| `seed`           |          | random  | Set for reproducibility.                    |

The Wan-specific validation rules (`(frames - 1) % 4` and `% 8 grid`)
fail loudly rather than silently rounding — silent rounding hides the
fact that the rendered clip is shorter or differently sized than the
caller asked for, which is a much harder bug to diagnose downstream.

---

## ComfyUI requirements

The worker is intentionally thin — all the heavy lifting is the
ComfyUI HTTP API. You need a ComfyUI instance that has:

1. The **WanVideoWrapper** custom nodes installed
   (`ComfyUI-WanVideoWrapper`) — provides `WanVideoModelLoader`,
   `WanVideoSampler`, `WanVideoEmptyEmbeds`, `WanVideoDecode`,
   `WanVideoVAELoader`, `WanVideoTextEncode`, `LoadWanVideoT5TextEncoder`.
2. The **VideoHelperSuite** custom nodes
   (`ComfyUI-VideoHelperSuite`) — provides `VHS_VideoCombine` for
   mp4 encoding.
3. The Wan 2.1 T2V 1.3B weights placed in ComfyUI's standard folders:
   - `ComfyUI/models/diffusion_models/wan2.1_t2v_1.3B_bf16.safetensors`
   - `ComfyUI/models/vae/Wan2.1_VAE.safetensors`
   - `ComfyUI/models/text_encoders/umt5-xxl-enc-bf16.safetensors`
4. ComfyUI started bound to the 3060:

   ```bash
   cd ComfyUI
   python main.py --listen 127.0.0.1 --port 8188 --cuda-device 1
   ```

The workflow at `workflows/wan21_1.3b_t2v_api.json` is the **API-format**
ComfyUI graph (not the UI-format saved from the editor). The worker loads
it, splices in this job's `prompt`/`width`/`height`/etc, submits via
`POST /prompt`, polls `/history/{prompt_id}` until completion, and pulls
the mp4 back via `/view`.

If your filenames differ from the defaults above, point the loader
fields in the workflow JSON at your filenames — every model file
is selected by name within the standard ComfyUI folder.

---

## Setup

### Prerequisites

- Linux with NVIDIA driver supporting CUDA 12.x or newer
- Python 3.10+ (the worker itself; ComfyUI has its own env requirements)
- An already-running ComfyUI with the dependencies above
- ffmpeg in the ComfyUI environment (VHS_VideoCombine needs it)

### Install

```bash
git clone https://github.com/outlast85/wan21-worker.git
cd wan21-worker
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill in MANAGER_URL, VIDEOGEN_WORKER_SECRET, BLOB_READ_WRITE_TOKEN.
# Keep CUDA_VISIBLE_DEVICES=1 if you're following the dual-GPU rig diagram.
```

### Run

```bash
set -a; source .env; set +a
python wan21-worker.py
```

### systemd

A generic unit lives at [`systemd/wan21-worker.service`](./systemd/wan21-worker.service).
Edit `WorkingDirectory`, `EnvironmentFile`, and `ExecStart` for your
install, then:

```bash
cp systemd/wan21-worker.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now wan21-worker
journalctl --user -u wan21-worker -f
```

---

## File layout

```
wan21-worker/
├── wan21-worker.py                       # the worker itself
├── workflows/
│   └── wan21_1.3b_t2v_api.json           # ComfyUI API-format workflow
├── README.md                             # this file
├── LICENSE                               # MIT
├── .env.example                          # placeholder env vars
├── .gitignore
├── requirements.txt                      # just `requests`
└── systemd/
    └── wan21-worker.service              # generic user unit
```

---

## License

MIT — see [`LICENSE`](./LICENSE).

## Author

Gal Cohen — [github.com/outlast85](https://github.com/outlast85)
