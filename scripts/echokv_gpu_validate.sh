#!/usr/bin/env bash
# Validate the EchoKV vLLM plugin on a CUDA machine, end to end.
#
#   export HF_TOKEN=hf_...                             # access to the gated Llama repos
#   bash scripts/echokv_gpu_validate.sh                # Llama-3.1-8B, 1 GPU
#   MODEL=meta-llama/Llama-3.1-70B-Instruct TP=4 bash scripts/echokv_gpu_validate.sh
#   ECHOKV_GPU_UTIL=0.5 bash scripts/echokv_gpu_validate.sh   # if vLLM says free memory is too low
#   SETUP_ONLY=1 bash scripts/echokv_gpu_validate.sh       # install + GPU checks only
#
# Steps: install vLLM 0.32.0 + this plugin into ./.venv-gpu (Python 3.12 via
# uv; vLLM 0.32 needs >= 3.11), run the unit tests (the Triton kernels
# compile and run natively and are checked against the PyTorch oracle), the
# end-to-end vLLM test, the quality sweep and the throughput/capacity
# benchmark. Everything is logged to results/echokv_gpu/<model>/; a failing
# step is recorded and the remaining steps still run.
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
TP=${TP:-1}
KV_GIB=${KV_GIB:-8}
OUT=results/echokv_gpu/$(basename "$MODEL")
mkdir -p "$OUT"
FAILED=()

die() { echo "ERROR: $*" >&2; exit 1; }

# -- preflight ---------------------------------------------------------------
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: this needs a CUDA GPU machine"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$OUT/gpus.txt"
NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
[ "$NGPU" -ge "$TP" ] || die "TP=$TP but only $NGPU GPU(s) visible"

installed() {  # an interrupted install leaves a Python without the packages
  [ -x .venv-gpu/bin/python ] && .venv-gpu/bin/python -c \
    'import importlib.util as u, sys; sys.exit(not (u.find_spec("vllm") and u.find_spec("echokv_vllm")))'
}
if ! installed; then
  echo "== installing (first run only, a few minutes)"
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null; then
    # pip --user is blocked on PEP 668 systems (Ubuntu 24.04, DGX OS): fall back
    # to uv's official installer, which also installs into ~/.local/bin.
    python3 -m pip install -q --user uv 2>/dev/null \
      || curl -LsSf https://astral.sh/uv/install.sh | sh \
      || die "could not install uv"
  fi
  [ -x .venv-gpu/bin/python ] || uv venv --python 3.12 .venv-gpu || die "uv venv failed"
  uv pip install --python .venv-gpu/bin/python "vllm==0.32.0" datasets pytest "huggingface_hub[cli]" ninja \
    || die "installing vLLM 0.32.0 failed"
  uv pip install --python .venv-gpu/bin/python -e . || die "installing echokv_vllm failed"
fi
PY=.venv-gpu/bin/python
# torch.compile / JIT kernel builds spawn tools like ninja from PATH.
export PATH="$PWD/.venv-gpu/bin:$HOME/.local/bin:$PATH"
if ! command -v ninja >/dev/null; then  # venvs created before ninja was added
  uv pip install --python "$PY" -q ninja || die "installing ninja failed"
fi
export VLLM_ALLOW_INSECURE_SERIALIZATION=1

# The vLLM wheel pins a CUDA build of PyTorch; an older NVIDIA driver cannot
# run it (common on rented machines). Fail here with the versions involved.
$PY - <<'EOF' || die "PyTorch cannot use the GPU (see above): update the NVIDIA driver to one that supports this CUDA version"
import torch
print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, devices {torch.cuda.device_count()}")
assert torch.cuda.is_available()
print("GPU 0:", torch.cuda.get_device_name(0), "sm_%d%d" % torch.cuda.get_device_capability(0))
EOF
[ "${SETUP_ONLY:-0}" = 1 ] && { echo "Setup done (.venv-gpu)."; exit 0; }

$PY - "$MODEL" <<'EOF' || die "cannot read $MODEL from Hugging Face: set HF_TOKEN (or run 'huggingface-cli login') with access to that repo"
import sys
from huggingface_hub import hf_hub_download
hf_hub_download(sys.argv[1], "config.json")
EOF

run() {  # run <name> <command...>: log to $OUT/<name>.txt, keep going on failure
  local name=$1; shift
  echo "== $name"
  if "$@" 2>&1 | tee "$OUT/$name.txt"; then :; else FAILED+=("$name"); fi
}

# -- steps -------------------------------------------------------------------
run unit_tests $PY -m pytest -q tests/echokv_vllm
run e2e_test $PY -m pytest -q -m slow tests/echokv_vllm/test_vllm_e2e.py
run quality $PY evaluation/serving/echokv_quality_sweep.py --model "$MODEL" --tp "$TP" \
  --dtype bfloat16 --kv-cache-mib 8192 --passages 32 --passage-tokens 2048 --quiet \
  --out "$OUT/quality.json"
run throughput $PY evaluation/serving/echokv_throughput.py --model "$MODEL" --tp "$TP" \
  --kv-cache-gib "$KV_GIB" --num-prompts 256 --input-len 1024 --output-len 256 \
  --out "$OUT/throughput.json"

echo
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "All steps passed. Results: $OUT/"
else
  echo "Failed steps: ${FAILED[*]} (logs in $OUT/). Send the whole $OUT/ folder."
  exit 1
fi
