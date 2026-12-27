# EchoKV vs stock vLLM: 20261227_071718_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```

```

## Decode kernel, microseconds per layer and step (x flash-attention; lower is better)

| sequences x tokens | flash bf16 | INT4 main | INT4 new | INT8 main | INT8 new |
|---|---|---|---|---|---|
| 64x1024 | 107 | 238 (2.23x) | 98 (0.92x) | 241 (2.25x) | 109 (1.01x) |
| 16x8192 | 185 | 455 (2.45x) | 180 (0.97x) | 468 (2.52x) | 198 (1.07x) |
| 32x8192 | 370 | 891 (2.41x) | 346 (0.94x) | 939 (2.54x) | 384 (1.04x) |
| 4x32768 | 189 | 465 (2.47x) | 168 (0.89x) | 472 (2.50x) | 181 (0.96x) |

main's kernel is autotuned on this batch; inside vLLM it was tuned on a warmup batch, so it may have been slower.

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens |
|---|---|---|---|
| 256 x (1024 in, 256 out) | stock | 3,540 (1.00x) | 65,536 (1.00x) |
| 256 x (1024 in, 256 out) | echokv-int4 | 4,576 (1.29x) | 195,072 (2.98x) |
| 256 x (1024 in, 256 out) | echokv-live-mem4 | 4,605 (1.30x) | 195,072 (2.98x) |
