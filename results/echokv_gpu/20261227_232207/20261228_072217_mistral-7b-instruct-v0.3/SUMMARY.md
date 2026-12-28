# EchoKV vs stock vLLM: 20261228_072217_mistral-7b-instruct-v0.3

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
| 256 x (1024 in, 1024 out) | stock | 3,543 (1.00x) | 65,536 (1.00x) |  |  |
| 256 x (1024 in, 1024 out) | echokv-int4 | 5,420 (1.53x) | 195,072 (2.98x) | 4.00 | 0 / 0 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit-live-auto | 6,090 (1.72x) | 216,704 (3.31x) | 3.49 | 99,669 / 138,489 |
| 64 x (8192 in, 1024 out) | stock | 637 (1.00x) | 65,536 (1.00x) |  |  |
| 64 x (8192 in, 1024 out) | echokv-int4 | 1,108 (1.74x) | 195,072 (2.98x) | 4.00 | 0 / 0 |
| 64 x (8192 in, 1024 out) | echokv-3.5bit-live-auto | 1,089 (1.71x) | 216,704 (3.31x) | 3.49 | 77,491 / 140,931 |

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 65,536 |  |  | 92 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-int4 | 195,072 |  |  | 93 of 96 | 0.02 / 0.10 | 1.41 ± 0.12 | +0.0009 ± 0.0011 |  | 4.00 |
| echokv-3.5bit-live-auto | 216,704 |  |  | 91 of 96 | 0.10 / 1.33 | 1.13 ± 0.13 | +0.0000 ± 0.0008 |  | 3.51 |
