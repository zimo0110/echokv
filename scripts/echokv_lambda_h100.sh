#!/usr/bin/env bash
# The new kernels (branch fast-decode) against stock vLLM on one rented H100,
# e.g. a Lambda Cloud 1x H100 with a plain Ubuntu / Lambda Stack image.
#
# From this Mac, copy the working tree over, then run it there in tmux:
#
#   rsync -az --exclude .venv --exclude .venv-gpu --exclude results --exclude paper \
#         --exclude LOGS ./ ubuntu@<ip>:echokv/
#   ssh ubuntu@<ip>
#   tmux new -s echokv
#   cd echokv && bash scripts/echokv_lambda_h100.sh                       # everything, ~80 min
#   cd echokv && STEPS="setup check kernel short" bash scripts/echokv_lambda_h100.sh   # ~25 min first look
#
# Back on the Mac:  rsync -az ubuntu@<ip>:echokv/results/echokv_gpu/ results/echokv_gpu/
#
# Lambda bills until the instance is TERMINATED, also after this script stops.
#
#   setup     vLLM 0.32.0 + plugin into .venv-gpu, model weights                      ~10 min
#   check     unit tests and real-vLLM tests on this GPU; stops here if any fail       ~6 min
#   kernel    decode kernel alone: flash-attention, new, and main's (round 7)          ~5 min
#   mixed     decode kernel on caches mixing INT8, INT4 and INT2 at INT4's memory         ~3 min
#   shrink    only the shrinking part of "mixed" (not in the default steps)              ~1 min
#   pressure  256 x (1K in, 1K out) with a full cache that shrinks old blocks all the time  ~5 min
#   profile   64 x (1K in, 128 out): GPU time per kernel                               ~5 min
#   short     256 x (1K in, 256 out): the case EchoKV lost (0.90x)                     ~7 min
#   out1k     256 x (1K in, 1K out): decode-heavy                                      ~5 min
#   out8k     64 x (8K in, 1K out)                                                     ~7 min
#   out32k    32 x (32K in, 256 out), not in the default steps; set KV_GIB=16 or more       ~2 min per config
#   latency   serving 8K in / 256 out, 16 and 32 users                                ~10 min
#   cap7      the same at 16 users, EchoKV held to stock's 7 running requests          ~4 min
#   prefix    prompts sharing 8K prefixes, prefix caching on, 8 users: a set only
#             EchoKV's cache holds (16 prefixes) and one both hold (5)                ~12 min
#   quality   WikiText perplexity at 2K and 8K context: stock, INT8, INT4              ~9 min
#             (TAUS="0.003 0.01" LIVE_BITS=6 adds the live controller)
#   tasks     GSM8K with 4K-token prompts, 8K retrieval and drift from stock on real text,
#             all with a full cache (TASKS: configs, TASK_ARGS: sizes)                        ~5 min per config
#   again     a second question about 8K documents that are still cached: quality and time       ~2 min per config
#             (AGAIN: configs). Not in the default steps
#   drop      40 documents of 8K, more than the GPU holds, each asked about again: what it is worth to keep dropped
#             blocks in the CPU's memory (DROP: configs). Not in the default steps                 ~2 min per config
#   auto      ECHOKV_AUTO: the work changes twice while the server runs; drift of every request against stock, bits and
#             throughput per phase (AUTO: configs, AUTO_ARGS: sizes). Not in the default steps            ~6 min per config
#   out8k_big   192 x (8K in, 1K out) with a 40 GiB cache, what a server on this GPU would use. Not in the default steps   ~4 min per config
#   hard      math, code and long reasoning, with and without thinking, and drift on the same texts (HARD: configs, HARD_ARGS: sizes;
#             set MODEL=Qwen/Qwen3-8B). Runs the code the model writes. Not in the default steps       ~12 min per config
#   out1k_kept   out1k with prefix caching on, so that every block vLLM drops is copied out for nothing (KEPT: configs)
#
# CONFIGS="stock echokv-int4 echokv-live-mem6" sets what profile, out1k, out8k, out32k and
# latency compare; PRESSURE does the same for pressure; USERS="16" sets the latency step's concurrency levels.
#
# Every comparison runs stock in the same session with the same KV memory
# (8 GiB; EchoKV's residual buffer counts against its share). Results and the
# summary table: results/echokv_gpu/<date>_<model>/SUMMARY.md
set -uo pipefail
cd "$(dirname "$0")/.."

MODEL=${MODEL:-unsloth/Llama-3.1-8B-Instruct}  # ungated mirror, no token needed
KV=${KV_GIB:-8}
STEPS=${STEPS:-setup check kernel mixed pressure profile short out1k out8k latency cap7 prefix quality tasks}
OUT=${OUT:-results/echokv_gpu/$(date +%Y%m%d_%H%M%S)_$(basename "$MODEL")}
# PY=... uses a Python that already has vLLM + this plugin (scripts/modal_bench_h100.py does).
OWN_PY=${PY:-}
PY=${PY:-.venv-gpu/bin/python}
BASELINE=0cb1619  # main, round 7
read -ra CONFIGS <<< "${CONFIGS:-stock echokv-int4}"
read -ra PRESSURE <<< "${PRESSURE:-stock echokv-int4 echokv-shrink-mem6}"
read -ra TASKS <<< "${TASKS:-stock echokv-int4 echokv-4bit echokv-3bit}"
read -ra AGAIN <<< "${AGAIN:-stock echokv-int4 echokv-3.5bit-live-auto echokv-3.5bit-live-auto-spare}"
read -ra DROP <<< "${DROP:-stock stock-offload echokv-int4 echokv-int4-spare echokv-3.5bit-live-auto-spare}"
read -ra AUTO <<< "${AUTO:-stock echokv-int4 echokv-auto-low echokv-auto vllm-int4 echokv-4bit-live-auto echokv-3.5bit-live-auto vllm-turboquant4 echokv-auto-low-again}"
read -ra HARD <<< "${HARD:-stock vllm-fp8 echokv-int4}"
read -ra KEPT <<< "${KEPT:-echokv-int4 echokv-int4-spare echokv-3.5bit-live-auto echokv-3.5bit-live-auto-spare}"
read -ra USERS <<< "${USERS:-16 32}"
read -ra TAUS <<< "${TAUS:-}"
export ECHOKV_GPU_UTIL=${ECHOKV_GPU_UTIL:-0.7} VLLM_ALLOW_INSECURE_SERIALIZATION=1
export PATH="$PWD/.venv-gpu/bin:$HOME/.local/bin:$PATH"
# FlashInfer's sampler compiles with nvcc on first use, which the image may not have.
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "$OUT"
FAILED=()
LIMIT=(timeout -k 90 "${STEP_LIMIT:-25m}")

want() { [[ " $STEPS " == *" $1 "* ]]; }
run() {  # run <name> <command...>: log to $OUT/<name>.txt, keep going on failure
  local name=$1; shift
  echo "== $name ($(date +%H:%M))"
  # A hang must not run up the bill. (Shell functions put the limit on what they start.)
  [ "$(type -t "$1")" = function ] || set -- "${LIMIT[@]}" "$@"
  if "$@" 2>&1 | tee "$OUT/$name.txt"; then return 0; fi
  FAILED+=("$name"); return 1
}

command -v nvidia-smi >/dev/null || { echo "no nvidia-smi: this needs a CUDA GPU machine"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv | tee "$OUT/gpus.txt"
{ git rev-parse HEAD; git status --short -- echokv_vllm evaluation scripts tests; } > "$OUT/code.txt" 2>/dev/null || true
[ -z "${CODE_ID:-}" ] || echo "$CODE_ID" > "$OUT/code.txt"  # set by modal_bench_h100.py: its upload has no git
git diff HEAD -- echokv_vllm evaluation/serving scripts > "$OUT/code.diff" 2>/dev/null || true
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q H100 || echo "WARNING: not an H100"

# torch 2.13 is built for CUDA 13.0, which needs driver 580 or NVIDIA's
# compatibility libraries (data center GPUs only).
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [ "${driver%%.*}" -lt 580 ]; then
  echo "driver $driver is older than CUDA 13.0 needs: using cuda-compat libraries"
  compat=$(bash scripts/cuda_compat.sh) || { echo "could not fetch cuda-compat; update the driver to 580+ instead"; exit 1; }
  export LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

need=()
[ -n "$OWN_PY" ] || for tool in gcc:build-essential git:git curl:curl; do  # Triton builds its CUDA driver module with gcc
  command -v "${tool%%:*}" >/dev/null || need+=("${tool##*:}")
done
if [ ${#need[@]} -gt 0 ]; then
  { sudo apt-get update -q && sudo apt-get install -y -q "${need[@]}"; } || { echo "please install: ${need[*]}"; exit 1; }
fi

if want setup || [ ! -x "$PY" ]; then
  [ -n "$OWN_PY" ] || SETUP_ONLY=1 bash scripts/echokv_gpu_validate.sh || exit 1
  $PY -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], ignore_patterns=['original/*', '*.pth', '*.gguf'])" "$MODEL" \
    || { echo "could not download $MODEL"; exit 1; }
fi

unit_tests() {  # independent parts, side by side
  local t=tests/echokv_vllm pids=() ok=0
  "${LIMIT[@]}" $PY -m pytest -q $t/test_decode_kernel.py > "$OUT/unit_decode.txt" 2>&1 & pids+=($!)
  "${LIMIT[@]}" $PY -m pytest -q $t/test_prefill_kernel.py $t/test_step_path.py > "$OUT/unit_prefill_write.txt" 2>&1 & pids+=($!)
  "${LIMIT[@]}" $PY -m pytest -q $t --ignore $t/test_decode_kernel.py --ignore $t/test_prefill_kernel.py \
    --ignore $t/test_step_path.py > "$OUT/unit_rest.txt" 2>&1 & pids+=($!)
  for p in "${pids[@]}"; do wait "$p" || ok=1; done
  tail -n 15 "$OUT"/unit_decode.txt "$OUT"/unit_prefill_write.txt "$OUT"/unit_rest.txt
  return $ok
}
e2e_tests() {  # separate small engines side by side; correctness only, nothing is timed
  local pids=() names=(live replay matches full_eager full_graphs policy priced_eager priced_graphs scores_eager scores_graphs) ok=0 i
  local tests=(test_live_mixed_tiers_in_vllm test_decode_steps_replay_cuda_graphs test_cuda_graph_decode_matches_eager
    'test_full_cache_shrinks_old_blocks_in_vllm[False]' 'test_full_cache_shrinks_old_blocks_in_vllm[True]' test_policy_picks_shrinks_in_vllm
    'test_priced_tiers_at_a_fractional_budget_in_vllm[False]' 'test_priced_tiers_at_a_fractional_budget_in_vllm[True]'
    'test_live_scores_in_vllm[False]' 'test_live_scores_in_vllm[True]')
  for i in "${!tests[@]}"; do
    ECHOKV_GPU_UTIL=0.1 "${LIMIT[@]}" $PY -m pytest -q -m slow "tests/echokv_vllm/test_vllm_e2e.py::${tests[$i]}" \
      > "$OUT/e2e_${names[$i]}.txt" 2>&1 & pids+=($!)
  done
  for i in "${!pids[@]}"; do wait "${pids[$i]}" || { ok=1; echo "FAILED: ${tests[$i]}"; }; done
  for i in "${names[@]}"; do tail -n 25 "$OUT/e2e_$i.txt"; done
  return $ok
}
tune_tests() {  # changing the bits while running, and live checks: one small engine at a time in each
  local pids=() names=(bits_up bits_down bits_cached check_agrees check_hidden check_chunks spare_again spare_room spare_drop spare_drop_mp finds_bits) ok=0 i
  local tests=('test_capacity_changes_while_running[path0]' 'test_capacity_changes_while_running[path1]'
    test_bits_change_with_prefix_caching test_check_agrees_with_the_quality_benchmark test_checks_change_nothing_for_clients test_a_check_in_several_chunks
    test_a_cached_document_is_as_good_as_new_when_it_is_read_again test_running_requests_recover_when_others_finish
    'test_documents_come_back_after_vllm_dropped_them[0]' 'test_documents_come_back_after_vllm_dropped_them[1]' test_the_server_finds_its_own_setting)
  for i in "${!tests[@]}"; do
    local file=test_self_tuning; [[ ${names[$i]} == spare_* ]] && file=test_spare; [[ ${names[$i]} == finds_* ]] && file=test_tuner
    ECHOKV_GPU_UTIL=0.1 "${LIMIT[@]}" $PY -m pytest -q -s -m slow "tests/echokv_vllm/$file.py::${tests[$i]}" \
      > "$OUT/tune_${names[$i]}.txt" 2>&1 & pids+=($!)
  done
  for i in "${!pids[@]}"; do wait "${pids[$i]}" || { ok=1; echo "FAILED: ${tests[$i]}"; }; done
  for i in "${names[@]}"; do tail -n 25 "$OUT/tune_$i.txt"; done
  return $ok
}
if want check; then
  run unit unit_tests
  run e2e e2e_tests
  run tune tune_tests
  if [ ${#FAILED[@]} -gt 0 ] && [ "${FORCE:-0}" != 1 ]; then
    echo "Checks failed (${FAILED[*]}): stopping before the benchmarks. Logs: $OUT/. FORCE=1 runs them anyway."
    exit 1
  fi
fi

if want kernel; then
  run kernel_new $PY evaluation/serving/echokv_decode_bench.py --label new --out "$OUT/kernel_new.json"
  mkdir -p .baseline
  # Without git history (Modal), .baseline was filled in before the upload.
  if git archive "$BASELINE" echokv_vllm 2>/dev/null | tar -x -C .baseline 2>/dev/null \
    || [ -d .baseline/echokv_vllm ]; then
    run kernel_main env PYTHONPATH="$PWD/.baseline" $PY evaluation/serving/echokv_decode_bench.py --label main --out "$OUT/kernel_main.json"
  else
    echo "no git history here: skipping main's kernel"
  fi
fi

want mixed && run mixed $PY evaluation/serving/echokv_mixed_bench.py --out "$OUT/mixed.json"
want shrink && run shrink $PY evaluation/serving/echokv_mixed_bench.py --shapes --out "$OUT/shrink.json"

want profile && run profile $PY evaluation/serving/echokv_profile.py --model "$MODEL" --kv-cache-gib "$KV" \
  --num-prompts 64 --input-len 1024 --output-len 128 --configs "${CONFIGS[@]}" --out "$OUT/profile.json"

want auto && run auto env ECHOKV_GPU_UTIL=0.8 $PY evaluation/serving/echokv_auto_bench.py --model "$MODEL" --kv-cache-gib "$KV" \
  --configs "${AUTO[@]}" ${AUTO_ARGS:-} --out "$OUT/auto.json"

want drop && run drop $PY evaluation/serving/echokv_again.py --drop --docs 40 --model "$MODEL" --kv-cache-gib "$KV" \
  --configs "${DROP[@]}" --out "$OUT/drop.json"

tput() {  # tput <name> <prompts> <in> <out> <configs...>
  local name=$1 n=$2 i=$3 o=$4; shift 4
  run "$name" $PY evaluation/serving/echokv_throughput.py --model "$MODEL" --kv-cache-gib "$KV" \
    --num-prompts "$n" --input-len "$i" --output-len "$o" ${EXTRA:-} --configs "$@" --out "$OUT/$name.json"
}
want short && tput tput_1k_256 256 1024 256 stock echokv-int4 echokv-live-mem4
want out1k && tput tput_1k_1k 256 1024 1024 "${CONFIGS[@]}"
want out1k_kept && EXTRA=--prefix-caching tput tput_1k_1k_kept 256 1024 1024 "${KEPT[@]}"
want out8k && tput tput_8k_1k 64 8192 1024 "${CONFIGS[@]}"

want out8k_big && KV=40 tput tput_8k_1k_big 192 8192 1024 "${CONFIGS[@]}"

want out32k && tput tput_32k_256 32 32768 256 "${CONFIGS[@]}"

want pressure && tput tput_pressure 256 1024 1024 "${PRESSURE[@]}"

serve() {  # serve <name> <extra args...>
  local name=$1; shift
  run "$name" $PY evaluation/serving/echokv_latency.py --model "$MODEL" --kv-cache-gib "$KV" \
    --input-len 8192 --output-len 256 "$@" --out "$OUT/$name.json"
}
want latency && serve serve_8k --concurrency "${USERS[@]}" --prompts-per-level 4 --configs "${CONFIGS[@]}"
want cap7 && serve serve_8k_cap7 --concurrency 16 --prompts-per-level 4 --max-num-seqs 7 --configs echokv-int4
want prefix && serve serve_prefix_large --prefixes 16 --concurrency 8 --prompts-per-level 16 --configs stock echokv-int4
want prefix && serve serve_prefix_small --prefixes 5 --concurrency 8 --prompts-per-level 16 --configs stock echokv-int4

if want quality; then
  q() { "${LIMIT[@]}" $PY evaluation/serving/echokv_quality_sweep.py --model "$MODEL" --dtype bfloat16 --kv-cache-mib 8192 \
    --static 8 4 --taus "${TAUS[@]}" --mem-bits "${LIVE_BITS:-6}" --quiet "$@"; }
  run quality_2k q --passages 32 --passage-tokens 2048 --out "$OUT/quality_2k.json"
  run quality_8k q --passages 16 --passage-tokens 8192 --join-articles --out "$OUT/quality_8k.json"
fi

want tasks && run tasks $PY evaluation/serving/echokv_task_quality.py --model "$MODEL" --kv-cache-gib "$KV" \
  --configs "${TASKS[@]}" ${TASK_ARGS:-} --out "$OUT/tasks.json"

want hard && run hard $PY evaluation/serving/echokv_hard.py --model "$MODEL" --configs "${HARD[@]}" ${HARD_ARGS:-} --out "$OUT/hard.json"

want again && run again $PY evaluation/serving/echokv_again.py --model "$MODEL" --kv-cache-gib "$KV" \
  --configs "${AGAIN[@]}" --out "$OUT/again.json"

$PY evaluation/serving/echokv_report.py "$OUT" | tee "$OUT/SUMMARY.md"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "Failed: ${FAILED[*]} (logs in $OUT/)"
  exit 1
fi
