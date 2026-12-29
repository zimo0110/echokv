"""Run scripts/echokv_bench_h100.sh on Modal H100s instead of a local machine.

One-time setup:

    pip install modal
    modal token new                       # or set MODAL_TOKEN_ID / MODAL_TOKEN_SECRET

Run:

    modal run scripts/modal_bench_h100.py                         # smoke test, 1x H100, ~15 min
    modal run --detach scripts/modal_bench_h100.py --steps all    # full run, 4x H100, ~2.5 h
    modal run --detach scripts/modal_bench_h100.py --script graphs   # echokv_bench_graphs.sh, 1x H100, ~35 min
    # fast-decode branch vs stock and main's kernel: first look (~25 min), then everything (~80 min)
    modal run --detach scripts/modal_bench_h100.py --script fast --steps "setup check kernel short" --hours 0.75
    modal run --detach scripts/modal_bench_h100.py --script fast --hours 2

    # one comparison, with settings for the script (NAME=value, separated by ";")
    modal run --detach scripts/modal_bench_h100.py --script fast --steps "setup out1k latency quality" --hours 1 \\
        --settings "CONFIGS=stock echokv-int4 echokv-live-mem6; USERS=16; TAUS=0.003 0.01"

--hours is a hard limit: Modal stops the container, and the billing, when it is reached.

--steps takes the script's step names ("setup unit e2e profile8b" by
default for the h100 script, "all" for every step; the graphs script runs
all its steps by default). Any 70B step gets 4 GPUs, otherwise 1.
Always pass --detach: the command starts the run and returns, and the run goes on
if this machine sleeps (keep it awake while the weights download). Results are written
to the Modal volume "echokv-results" as they are produced; when the run has ended,
fetch them with the `modal volume get` command printed at the start.

The models are ungated mirrors, so no Hugging Face token is needed. Weights
are cached in the volume "echokv-hf-cache" (~16 GB for 8B, ~140 GB for 70B).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

LOCAL_REPO = Path(__file__).resolve().parents[1]
REMOTE_REPO = "/root/echokv"
SMOKE = "setup unit e2e profile8b"
SCRIPTS = {"h100": "scripts/echokv_bench_h100.sh", "graphs": "scripts/echokv_bench_graphs.sh",
           "fast": "scripts/echokv_lambda_h100.sh"}
BASELINE = "0cb1619"  # main, round 7: the fast script times its decode kernel too
MODEL8 = "unsloth/Llama-3.1-8B-Instruct"  # default in the graphs and fast scripts
MODEL70 = "unsloth/Llama-3.3-70B-Instruct"  # MODEL70 default in echokv_bench_h100.sh

if modal.is_local():  # the upload has no git history
    (LOCAL_REPO / ".baseline").mkdir(exist_ok=True)
    tar = subprocess.run(["git", "archive", BASELINE, "echokv_vllm"], cwd=LOCAL_REPO, capture_output=True)
    subprocess.run(["tar", "-x", "-C", str(LOCAL_REPO / ".baseline")], input=tar.stdout, check=not tar.returncode)

# torch 2.13 (pinned by vLLM 0.32.0) is built for CUDA 13.0; FlashInfer
# JIT-compiles kernels at first use, so the image needs a matching nvcc.
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential")
    .pip_install("vllm==0.32.0", "datasets", "pytest", "huggingface_hub[cli]", "ninja")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .add_local_dir(
        LOCAL_REPO,
        REMOTE_REPO,
        copy=True,
        ignore=[".git", ".venv*", "**/__pycache__", "results", "LOGS", "paper", "figures"],
    )
    .run_commands(f"pip install --no-deps -e {REMOTE_REPO}")
)

app = modal.App("echokv-bench-h100", image=image)
hf_cache = modal.Volume.from_name("echokv-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("echokv-results", create_if_missing=True)


@app.function(gpu="H100!", memory=40960, timeout=3600, volumes={"/cache": hf_cache, "/results": results})
def bench(steps: str, run_name: str, script: str = SCRIPTS["h100"], settings: dict | None = None) -> int:
    out = Path("/results") / run_name
    out.mkdir(parents=True, exist_ok=True)
    (Path(REMOTE_REPO) / "results").mkdir(exist_ok=True)
    (Path(REMOTE_REPO) / "results" / "echokv_gpu").symlink_to(out)

    done = threading.Event()

    def commit_periodically():  # keep partial results if the run dies or times out
        while not done.wait(300):
            results.commit()
            hf_cache.commit()

    threading.Thread(target=commit_periodically, daemon=True).start()
    env = {**os.environ, "PY": sys.executable, "HF_HOME": "/cache/hf", **(settings or {})}
    if steps != "all":
        env["STEPS"] = steps
    rc = subprocess.run(["bash", script], cwd=REMOTE_REPO, env=env).returncode
    done.set()
    results.commit()
    hf_cache.commit()
    return rc


@app.function(cpu=8, timeout=3600, volumes={"/cache": hf_cache})
def prefetch(model: str) -> None:
    """Download weights without paying for GPUs to wait on them."""
    os.environ["HF_HOME"] = "/cache/hf"  # read when huggingface_hub is imported
    from huggingface_hub import snapshot_download

    snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    hf_cache.commit()


@app.local_entrypoint()
def main(steps: str = "", hours: float = 0, script: str = "h100", settings: str = ""):
    extra = dict(s.strip().split("=", 1) for s in settings.split(";") if s.strip())
    git = lambda *a: subprocess.run(["git", *a], cwd=LOCAL_REPO, capture_output=True, text=True).stdout  # noqa: E731
    extra["CODE_ID"] = (git("rev-parse", "HEAD") + git("status", "--short", "--", "echokv_vllm", "evaluation", "scripts")).strip()
    steps = steps or (SMOKE if script == "h100" else "all")
    ngpu = 4 if script == "h100" and (steps == "all" or "70b" in steps) else 1
    hours = hours or (5 if ngpu == 4 else 1.5)
    run_name = time.strftime("%Y%m%d_%H%M%S")
    print(f"== {SCRIPTS[script]} on {ngpu}x H100, steps: {steps}, timeout {hours} h, run {run_name}")
    print(f"== to fetch the results: modal volume get echokv-results /{run_name} results/echokv_gpu/")
    if ngpu == 4:
        print(f"== downloading {MODEL70} on CPU first")
        prefetch.remote(MODEL70)
    if script == "fast":
        model = extra.get("MODEL", MODEL8)
        print(f"== downloading {model} on CPU first")
        prefetch.remote(model)
    # "H100!": plain "H100" lets Modal substitute H200s (it did for 20261101_183932).
    # spawn and leave: Modal cancels a .remote() call when this machine sleeps, even with --detach.
    call = bench.with_options(gpu=f"H100!:{ngpu}", timeout=int(hours * 3600)).spawn(steps, run_name, SCRIPTS[script], extra)
    print(f"== started {call.object_id}; this machine is no longer needed. When it has finished on modal.com, fetch the results as above.")
