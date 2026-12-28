"""Run evaluation/quality_contract/budget.py on one Modal H100 (simulated quantisation, no vLLM).

    modal run --detach scripts/modal_quality_contract.py --name llama8 --hours 1.5     # returns at once
    modal run scripts/modal_quality_contract.py --name llama8 --fetch                  # copy the results here

A new model for the plugin: run with --name X --model ORG/NAME --download --hours 0.2 --args=--table, --fetch it, then
    python -m evaluation.quality_contract.budget --out evaluation/quality_contract/results/X --table echokv_vllm/score_tables/NAME.npz

--download fetches new weights on a CPU machine first (keep this machine awake for that part).
--args is passed to budget.py. --hours is a hard limit on the GPU container, and so on the bill. Results go
to the volume "echokv-results" under quality_contract/ after every request; rerunning the same --name
continues where it stopped. Always pass --detach: without it the job ends when this command does.
"""

import os
import subprocess
import sys
import threading
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
MODEL = "unsloth/Llama-3.1-8B-Instruct"  # ungated mirror
OUT = "/results/quality_contract"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.16.0", "transformers==5.27.1", "datasets==5.2.0", "numpy==2.5.5", "accelerate")
    .env({"HF_HOME": "/cache/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
)
if modal.is_local():
    for d in ("evaluation/quality_contract", "echokv_vllm"):
        image = image.add_local_dir(REPO / d, f"/root/echokv/{d}", ignore=["**/__pycache__", "results"])

app = modal.App("echokv-quality-contract", image=image)
cache = modal.Volume.from_name("echokv-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("echokv-results", create_if_missing=True)


@app.function(cpu=4, timeout=3600, volumes={"/cache": cache})
def prefetch(model: str) -> None:
    """Download weights without paying for a GPU to wait."""
    from huggingface_hub import snapshot_download

    snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    cache.commit()


@app.function(gpu="H100!", cpu=4, memory=48 * 1024, timeout=3600, volumes={"/cache": cache, "/results": results})
def run(name: str, model: str, args: str) -> int:
    Path(OUT).mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    done = threading.Event()

    def commit():
        while not done.wait(60):
            results.commit()

    threading.Thread(target=commit, daemon=True).start()
    cmd = [sys.executable, "-u", "-m", "evaluation.quality_contract.budget", "--model", model, "--out", f"{OUT}/{name}", *args.split()]
    rc = subprocess.run(cmd, cwd="/root/echokv", env=os.environ).returncode
    done.set()
    results.commit()
    cache.commit()
    return rc


@app.local_entrypoint()
def main(name: str, hours: float = 1.0, model: str = MODEL, args: str = "", fetch: bool = False, download: bool = False):
    if fetch:
        dest = REPO / "evaluation" / "quality_contract" / "results"
        for f, needed in ((f"{name}_budget_calibration.npz", True), (f"{name}_budget_long.json", False)):  # no tests with --table
            subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "echokv-results", f"/quality_contract/{f}", str(dest / f)], check=needed)
        return
    if download:
        prefetch.remote(model)
    # spawn and leave: Modal cancels a .remote() call when this machine sleeps, even with --detach.
    call = run.with_options(timeout=int(hours * 3600)).spawn(name, model, args)
    print(f"== started {call.object_id}. This machine is no longer needed; collect results with --name {name} --fetch")
