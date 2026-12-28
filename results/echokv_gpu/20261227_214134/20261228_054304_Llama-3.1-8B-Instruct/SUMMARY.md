# EchoKV vs stock vLLM: 20261228_054304_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
6f28a2f6cb181224b0aa3d4b722f2aebe7319fcb
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 32 x (32768 in, 256 out) | stock | 121 (1.00x) | 131,072 (1.00x) |  |  |
| 32 x (32768 in, 256 out) | echokv-int4 | 150 (1.24x) | 404,160 (3.08x) | 4.00 | 0 / 0 |
| 32 x (32768 in, 256 out) | echokv-3.5bit-live | 148 (1.22x) | 448,896 (3.42x) | 3.56 | 130,979 / 189,265 |

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 131,072 |  |  | 32 of 32 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-3.5bit-live | 448,896 |  |  | 32 of 32 | 0.33 / 0.22 | 1.75 ± 0.48 | -0.0001 ± 0.0018 |  | 3.58 |
| echokv-int4 | 404,160 |  |  | 32 of 32 | 0.11 / 0.54 | 2.86 ± 0.17 | +0.0046 ± 0.0026 |  | 4.00 |
| echokv-3.5bit | 448,896 |  |  | 32 of 32 | 0.39 / 0.28 | 1.79 ± 0.44 | -0.0009 ± 0.0025 |  | 3.56 |
