"""Compile every EchoKV kernel for a GPU that is not here, and print what each costs.

    docker build -t echokv-triton-compile docker/triton-compile
    docker run --rm -v "$PWD":/work echokv-triton-compile python scripts/echokv_compile_check.py          # H100
    docker run --rm -v "$PWD":/work echokv-triton-compile python scripts/echokv_compile_check.py --arch 121  # Spark

Compiles down to machine code with the Triton version vLLM 0.32.0 ships, on
Llama-3.1-8B shapes, with every launch config the tuner may try. Fails if a
kernel does not compile. See echokv_offline_gpu.py for the columns.
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ["TRITON_INTERPRET"] = "0"
sys.path[:0] = [os.path.join(os.path.dirname(__file__), ".."), os.path.dirname(__file__)]

import torch  # noqa: E402

from echokv_offline_gpu import analyze, offline  # noqa: E402
from echokv_vllm.kernels import decode, prefill, score, shrink, tune, write  # noqa: E402
from echokv_vllm.tiered_cache import TieredKVCache, TieredLayout, new_stores  # noqa: E402

H, HQ, D, BS = 8, 32, 128, 64
DT = torch.bfloat16


def make_store(mem_bits: float, only_int4: bool) -> TieredKVCache:
    layout = TieredLayout(num_kv_heads=H, head_size=D, block_size=BS, mem_bits=mem_bits)
    return new_stores(layout, 8, residual_slots=8, residual_dtype=DT, only_int4=only_int4)[0]


def launch_decode(store):
    q = torch.zeros(4, HQ, D, dtype=DT)
    rows = torch.arange(4)
    decode._decode_triton(store, q, torch.zeros(4, 16, dtype=torch.int32), torch.full((4,), 1000), D**-0.5,
                          decode.BLOCKS_PER_SPLIT, rows, rows, torch.zeros_like(q), num_splits=6)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", type=int, default=90, help="sm version: 90 = H100, 121 = DGX Spark")
    args = p.parse_args()
    print(f"sm_{args.arch}   {'kernel':<44} warps regs shared  prog/SM spills instrs loop issue-cycles/iteration")

    def show(label, compiled):
        for name, _, k in compiled:
            a = analyze(k)
            print(f"        {label + name:<44} {a['warps']:>5} {a['regs']:>4} {a['shared_kb']:>5.0f}K {a['programs_per_sm']:>7}"
                  f" {a['spills']:>6} {a['instrs']:>6} {a['hot']:>4} {a['issue_cycles']:>6.0f}", flush=True)

    store = make_store(4, only_int4=False)
    from echokv_vllm.write_plan import stage_plan

    k = torch.zeros(BS, H, D, dtype=DT)
    meta, _ = stage_plan(store.planner.plan(torch.arange(BS)), "cpu")
    kref = torch.zeros(64, H, D)
    with offline(args.arch) as c:
        write._write_tokens_triton(store, k, k, meta, kref)
        write._finalize_k_triton(store, k, meta, 2)
        prefill.dequant_dense(store, prefill.DensePrefill([(0, 100, 300, 0)], [0], BS, "cpu"),
                              torch.zeros(1, 8, dtype=torch.int32), DT)
        rows = torch.zeros(5, 4, dtype=torch.long)
        shrink._apply_triton(store, rows[:4])
        shrink._apply_triton(store, rows.view(-1)[1:17].view(4, 4))  # rows at another alignment
    show("", c[:-2])
    assert c[-1][2] is c[-3][2] and c[-2][2] is c[-4][2], "the shrink kernels compile again for some row alignments"
    with offline(args.arch) as c:
        for nq in (8, 1):  # live scores: prompts, generating requests
            q, ids = torch.zeros(4 * nq, HQ, D, dtype=DT), torch.zeros(4, 16, dtype=torch.long)
            score._launch(store, q, q, torch.zeros(4, 16, H, nq * HQ // H, 4), ids, ids[:, 0], ids[:, 0:1].expand(4, nq).contiguous(), D**-0.5)
    show("", c)
    for only_int4 in (True, False):
        store = make_store(4, only_int4)
        for i, cfg in enumerate(tune.CANDIDATES):
            decode.LAUNCH[decode.launch_key(store.layout, HQ, only_int4)] = cfg
            with offline(args.arch) as c:
                launch_decode(store)
            show(f"{'int4' if only_int4 else 'any'} {'maxnreg=' + str(cfg['maxnreg']) + ' ' if 'maxnreg' in cfg else ''}",
                 c if i == 0 and only_int4 else c[:1])
    print("all kernels compiled")


if __name__ == "__main__":
    main()
