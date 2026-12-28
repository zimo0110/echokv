# EchoKV vs stock vLLM: 20261228_071917_Qwen3-8B

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
d0f8e641946cad7ca0e833496c768885ff959381
```

## Serving (x stock at the same number of users)

| workload | config | users | tok/s | TTFT p50 ms | TPOT p50 ms | E2E p50 ms | E2E p99 ms | cache hits |
|---|---|---|---|---|---|---|---|---|
| 8K random | stock | 16 | 384 (1.00x) | 5,565 (1.00x) | 14 (1.00x) | 9,785 (1.00x) | 12,482 (1.00x) |  |
| 8K random | stock | 32 | 389 (1.00x) | 17,056 (1.00x) | 14 (1.00x) | 20,575 (1.00x) | 21,803 (1.00x) |  |
| 8K random | echokv-int4 | 16 | 572 (1.49x) | 1,388 (0.25x) | 22 (1.63x) | 6,907 (0.71x) | 10,015 (0.80x) |  |
| 8K random | echokv-int4 | 32 | 594 (1.53x) | 7,057 (0.41x) | 30 (2.20x) | 11,783 (0.57x) | 18,851 (0.86x) |  |
| 8K random | echokv-3.5bit-live-auto | 16 | 568 (1.48x) | 1,400 (0.25x) | 23 (1.65x) | 7,196 (0.74x) | 10,102 (0.81x) |  |
| 8K random | echokv-3.5bit-live-auto | 32 | 603 (1.55x) | 3,149 (0.18x) | 34 (2.44x) | 11,725 (0.57x) | 20,194 (0.93x) |  |

At 8 GiB stock's cache holds about 65K tokens and EchoKV INT4's about 195K. The larger prefix set fits only EchoKV's (chosen to show capacity); the smaller one fits both.

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 58,240 | 90.1% | 0 / 0 | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 | 5.91 |  |
| echokv-int4 | 171,840 | 89.8% | 20 / 24 | 96 of 96 | 0.01 / 0.08 | 3.30 ± 0.31 | +0.0032 ± 0.0023 | 7.05 | 4.00 |
| echokv-3.5bit-live-auto | 190,912 | 90.4% | 17 / 13 | 96 of 96 | 0.01 / 0.08 | 2.33 ± 0.18 | +0.0021 ± 0.0019 | 6.88 | 3.49 |
| echokv-3bit-live-auto | 214,656 | 90.6% | 19 / 13 | 95 of 96 | 4.44 / 0.08 | 5.06 ± 0.57 | +0.0041 ± 0.0025 | 7.20 | 3.01 |
