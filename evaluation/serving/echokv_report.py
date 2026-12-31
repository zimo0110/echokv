"""One Markdown summary of a results folder written by scripts/echokv_lambda_h100.sh.

    python evaluation/serving/echokv_report.py results/echokv_gpu/<run>
"""

from __future__ import annotations

import json
import os
import sys


def load(out: str, name: str) -> dict | None:
    path = os.path.join(out, name + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def table(title: str, head: list[str], rows: list[list[str]]) -> None:
    print(f"\n## {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")


def ratio(x, base) -> str:
    return "" if not x or not base else f" ({x / base:.2f}x)"


def kernels(out: str) -> None:
    runs = {k: d for k in ("main", "new") if (d := load(out, f"kernel_{k}"))}
    if not runs:
        return
    rows = []
    for i, r in enumerate(next(iter(runs.values()))["rows"]):
        flash = r["flash_bf16"].get("us")
        row = [r["shape"], f"{flash:.0f}" if flash else "n/a"]
        for bits in ("int4", "int8"):
            for k in ("main", "new"):
                us = runs[k]["rows"][i][bits]["us"] if k in runs else None
                row.append(f"{us:.0f}{ratio(us, flash)}" if us else "n/a")
        rows.append(row)
    table("Decode kernel, microseconds per layer and step (x flash-attention; lower is better)",
          ["sequences x tokens", "flash bf16", "INT4 main", "INT4 new", "INT8 main", "INT8 new"], rows)
    print("\nmain's kernel is autotuned on this batch; inside vLLM it was tuned on a warmup batch, so it may have been slower.")


def throughput(out: str) -> None:
    rows = []
    for name in ("tput_1k_256", "tput_1k_1k", "tput_8k_1k", "tput_8k_1k_big", "tput_32k_256", "tput_pressure"):
        d = load(out, name)
        if not d:
            continue
        a, res = d["args"], d["results"]
        work = f"{a['num_prompts']} x ({a['input_len']} in, {a['output_len']} out), {a['kv_cache_gib']:g} GiB"
        base = res.get("stock") or {}
        for cfg, r in res.items():
            if "error" in r:
                rows.append([work, cfg, "FAILED", "", "", ""])
                continue
            rows.append([work, cfg, f"{r['output_tok_s']:,.0f}{ratio(r['output_tok_s'], base.get('output_tok_s'))}",
                         f"{r['kv_capacity_tokens']:,}{ratio(r['kv_capacity_tokens'], base.get('kv_capacity_tokens'))}",
                         f"{r['avg_bits_now']:.2f}" if r.get("avg_bits_now") else "",
                         f"{r['squeezed_blocks']:,} / {r['demoted_blocks']:,}" if "squeezed_blocks" in r else ""])
    if rows:
        table("Throughput (x stock; higher is better)",
              ["workload", "config", "output tok/s", "KV tokens", "bits at the end", "blocks shrunk to INT4 / INT2, all layers"], rows)


def serving(out: str) -> None:
    keys = [("output_throughput", "tok/s"), ("median_ttft_ms", "TTFT p50 ms"), ("median_tpot_ms", "TPOT p50 ms"),
            ("median_e2el_ms", "E2E p50 ms"), ("p99_e2el_ms", "E2E p99 ms")]
    rows, stock = [], {}
    for name, label in (("serve_8k", "8K random"), ("serve_8k_cap7", "8K random, EchoKV max 7 running"),
                        ("serve_prefix_large", ""), ("serve_prefix_small", "")):
        d = load(out, name)
        if d and d["args"].get("prefixes"):
            n = d["args"]["prefixes"]
            label = f"{n} shared 8K prefixes ({n * (d['args']['input_len'] - d['args']['suffix_len']) // 1000}K tokens)"
        for cfg, levels in (d or {"results": {}})["results"].items():
            if "error" in levels:
                rows.append([label, cfg, "", "FAILED: " + str((levels if "error" in levels else r)["error"])] + [""] * len(keys))
                continue
            for c, r in levels.items():
                kind = (name.removesuffix("_cap7"), c)
                if "error" in r:
                    rows.append([label, cfg, c, "FAILED: " + str((levels if "error" in levels else r)["error"])] + [""] * len(keys))
                    continue
                if cfg == "stock":
                    stock[kind] = r
                base = stock.get(kind, {})
                rows.append([label, cfg, c] + [
                    "n/a" if r.get(k) is None else f"{r[k]:,.0f}{ratio(r[k], base.get(k))}" for k, _ in keys]
                    + [f"{r['prefix_hit_rate']:.0%}" if "prefix_hit_rate" in r else ""])
    if rows:
        table("Serving (x stock at the same number of users)", ["workload", "config", "users"] + [h for _, h in keys] + ["cache hits"], rows)
        print("\nAt 8 GiB stock's cache holds about 65K tokens and EchoKV INT4's about 195K. The larger prefix set fits only "
              "EchoKV's (chosen to show capacity); the smaller one fits both.")


def profile(out: str) -> None:
    d = load(out, "profile")
    if not d:
        return
    rows = []
    for cfg, r in d.items():
        if "top_kernels" not in r:
            rows.append([cfg, "FAILED", "", ""])
            continue
        top = "; ".join(f"{k['name'][:40]} {k['ms']:.0f}" for k in r["top_kernels"][:5])
        rows.append([cfg, f"{r['wall_s']:.1f}", f"{r['gpu_busy_ms'] / 1000:.1f}", top])
    table("Profile, 64 x (1K in, 128 out)", ["config", "wall s", "GPU busy s", "top kernels, ms"], rows)


def quality(out: str) -> None:
    rows = []
    for name, ctx in (("quality_2k", "2K"), ("quality_8k", "8K")):
        d = load(out, name)
        for cfg, r in (d or {"results": {}})["results"].items():
            if "error" in r:
                rows.append([ctx, cfg, "FAILED", ""])
            else:
                rows.append([ctx, cfg, f"{r['nll']:.4f}", f"{r.get('delta_nll', 0.0):+.4f}"])
    if rows:
        table("WikiText NLL (nats per token; lower is better)", ["context", "config", "NLL", "vs stock"], rows)


def tasks(out: str) -> None:
    d = load(out, "tasks")
    if d:
        from echokv_task_quality import report

        print("\n## Answers with a full cache\n\n" + report(d["results"]))


def hard(out: str) -> None:
    d = load(out, "hard")
    if d:
        from echokv_hard import report

        print("\n## Math, code and long reasoning\n" + report(d["results"]))


def auto(out: str) -> None:
    d = load(out, "auto")
    if d:
        from echokv_auto_bench import report

        print("\n## A server that sets its own bits\n\n" + report(d["results"]))


def main() -> None:
    out = sys.argv[1]
    print(f"# EchoKV vs stock vLLM: {os.path.basename(os.path.normpath(out))}")
    for name in ("gpus.txt", "code.txt"):
        path = os.path.join(out, name)
        if os.path.exists(path):
            with open(path) as f:
                print("\n```\n" + f.read().strip() + "\n```")
    for section in (kernels, throughput, serving, profile, quality, tasks, hard, auto):
        section(out)


if __name__ == "__main__":
    main()
