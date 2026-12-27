# EchoKV vs stock vLLM: 20261227_222919_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
68e246ea7f0bcbafad044923cf3be7fb36250491
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 256 x (1024 in, 1024 out) | stock | 3,449 (1.00x) | 65,536 (1.00x) |  |  |
| 256 x (1024 in, 1024 out) | echokv-int4 | 5,328 (1.54x) | 195,072 (2.98x) | 4.00 | 0 / 0 |
| 256 x (1024 in, 1024 out) | echokv-4bit | 5,258 (1.52x) | 195,072 (2.98x) | 3.98 | 166,591 / 150,428 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit | 5,996 (1.74x) | 216,704 (3.31x) | 3.49 | 120,022 / 191,688 |
| 256 x (1024 in, 1024 out) | echokv-3bit | 5,957 (1.73x) | 243,712 (3.72x) | 3.01 | 55,843 / 202,994 |

## Serving (x stock at the same number of users)

| workload | config | users | tok/s | TTFT p50 ms | TPOT p50 ms | E2E p50 ms | E2E p99 ms | cache hits |
|---|---|---|---|---|---|---|---|---|
| 8K random | stock | 16 | 455 (1.00x) | 4,865 (1.00x) | 12 (1.00x) | 8,007 (1.00x) | 11,446 (1.00x) |  |
| 8K random | echokv-int4 | 16 | 603 (1.33x) | 1,124 (0.23x) | 22 (1.77x) | 6,733 (0.84x) | 9,375 (0.82x) |  |
| 8K random | echokv-4bit | 16 | 603 (1.33x) | 1,337 (0.27x) | 21 (1.72x) | 6,762 (0.84x) | 9,270 (0.81x) |  |
| 8K random | echokv-3.5bit | 16 | 604 (1.33x) | 1,341 (0.28x) | 21 (1.72x) | 6,737 (0.84x) | 9,287 (0.81x) |  |
| 8K random | echokv-3bit | 16 | 607 (1.34x) | 1,342 (0.28x) | 21 (1.71x) | 6,707 (0.84x) | 9,440 (0.82x) |  |

At 8 GiB stock's cache holds about 65K tokens and EchoKV INT4's about 195K. The larger prefix set fits only EchoKV's (chosen to show capacity); the smaller one fits both.
