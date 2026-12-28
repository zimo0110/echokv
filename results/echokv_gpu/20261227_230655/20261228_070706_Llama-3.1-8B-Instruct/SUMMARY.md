# EchoKV vs stock vLLM: 20261228_070706_Llama-3.1-8B-Instruct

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
| 8K random | stock | 16 | 454 (1.00x) | 4,876 (1.00x) | 12 (1.00x) | 8,026 (1.00x) | 11,474 (1.00x) |  |
| 8K random | stock | 32 | 464 (1.00x) | 12,741 (1.00x) | 12 (1.00x) | 16,082 (1.00x) | 19,269 (1.00x) |  |
| 8K random | echokv-int4 | 16 | 604 (1.33x) | 1,131 (0.23x) | 22 (1.78x) | 6,748 (0.84x) | 9,412 (0.82x) |  |
| 8K random | echokv-int4 | 32 | 661 (1.43x) | 2,751 (0.22x) | 32 (2.55x) | 10,800 (0.67x) | 18,710 (0.97x) |  |
| 8K random | echokv-3.5bit-live | 16 | 600 (1.32x) | 1,375 (0.28x) | 21 (1.72x) | 6,795 (0.85x) | 9,355 (0.82x) |  |
| 8K random | echokv-3.5bit-live | 32 | 641 (1.38x) | 2,347 (0.18x) | 36 (2.89x) | 11,454 (0.71x) | 20,444 (1.06x) |  |

At 8 GiB stock's cache holds about 65K tokens and EchoKV INT4's about 195K. The larger prefix set fits only EchoKV's (chosen to show capacity); the smaller one fits both.

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 65,536 | 78.8% | 0 / 0 | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 | 6.47 |  |
| echokv-int4 | 195,072 | 78.2% | 41 / 49 | 96 of 96 | 0.05 / 0.03 | 2.43 ± 0.09 | +0.0040 ± 0.0012 | 7.27 | 4.00 |
| echokv-3.5bit-live | 216,704 | 78.2% | 26 / 34 | 96 of 96 | 0.06 / 0.05 | 1.19 ± 0.08 | +0.0011 ± 0.0010 | 7.32 | 3.49 |
| echokv-3bit-live | 243,712 | 77.9% | 34 / 46 | 95 of 96 | 0.20 / 0.36 | 2.18 ± 0.21 | +0.0019 ± 0.0014 | 7.59 | 3.00 |
