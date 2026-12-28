# EchoKV vs stock vLLM: 20261228_020815_Qwen3-8B

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
2d3f7a40f49ab6e98c04446de0cd8d0010916f95
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 256 x (1024 in, 1024 out) | stock | 3,187 (1.00x) | 58,240 (1.00x) |  |  |
| 256 x (1024 in, 1024 out) | echokv-int4 | 4,837 (1.52x) | 171,840 (2.95x) | 4.00 | 0 / 0 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit-live-qwen3 | 4,932 (1.55x) | 190,912 (3.28x) | 3.49 | 204,295 / 244,451 |
| 64 x (8192 in, 1024 out) | stock | 529 (1.00x) | 58,240 (1.00x) |  |  |
| 64 x (8192 in, 1024 out) | echokv-int4 | 891 (1.69x) | 171,840 (2.95x) | 4.00 | 0 / 0 |
| 64 x (8192 in, 1024 out) | echokv-3.5bit-live-qwen3 | 992 (1.88x) | 190,912 (3.28x) | 3.49 | 117,699 / 276,857 |

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 58,240 |  |  | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-int4 | 171,840 |  |  | 96 of 96 | 0.01 / 0.08 | 3.11 ± 0.19 | +0.0005 ± 0.0019 |  | 4.00 |
| echokv-3.5bit-qwen3 | 190,912 |  |  | 96 of 96 | 0.01 / 0.07 | 2.20 ± 0.18 | +0.0013 ± 0.0016 |  | 3.49 |
| echokv-3.5bit-live-qwen3 | 190,912 |  |  | 96 of 96 | 0.00 / 0.07 | 3.89 ± 0.72 | +0.0005 ± 0.0028 |  | 3.50 |
| echokv-3bit-live-qwen3 | 214,656 |  |  | 96 of 96 | 0.01 / 0.07 | 7.08 ± 1.19 | +0.0014 ± 0.0038 |  | 3.01 |
