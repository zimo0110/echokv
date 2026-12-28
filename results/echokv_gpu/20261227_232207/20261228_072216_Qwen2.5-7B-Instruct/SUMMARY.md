# EchoKV vs stock vLLM: 20261228_072216_Qwen2.5-7B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
889a6c63a314f093aef42b3e136f8a7facb61022
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 256 x (1024 in, 1024 out) | stock | 7,307 (1.00x) | 149,760 (1.00x) |  |  |
| 256 x (1024 in, 1024 out) | echokv-int4 | 9,005 (1.23x) | 462,464 (3.09x) | 4.00 | 0 / 0 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit-live-auto | 9,554 (1.31x) | 513,472 (3.43x) | 3.51 | 168,322 / 77,049 |
| 64 x (8192 in, 1024 out) | stock | 1,319 (1.00x) | 149,760 (1.00x) |  |  |
| 64 x (8192 in, 1024 out) | echokv-int4 | 1,506 (1.14x) | 462,464 (3.09x) | 4.00 | 0 / 0 |
| 64 x (8192 in, 1024 out) | echokv-3.5bit-live-auto | 1,476 (1.12x) | 513,472 (3.43x) | 3.52 | 109,906 / 75,992 |

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 149,760 |  |  | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-int4 | 462,464 |  |  | 96 of 96 | 0.00 / 0.06 | 3.18 ± 0.67 | +0.0027 ± 0.0012 |  | 4.00 |
| echokv-3.5bit-live-auto | 513,472 |  |  | 96 of 96 | 0.00 / 0.40 | 1.65 ± 0.17 | +0.0023 ± 0.0008 |  | 3.52 |
