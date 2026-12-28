# EchoKV vs stock vLLM: 20261228_091636_mistral-7b-instruct-v0.3

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
e56d5cb6e9edb67b170d382df502cdbb03c74a60
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 64 x (8192 in, 1024 out) | echokv-int4 | 1,124 | 195,072 | 4.00 | 0 / 0 |
| 64 x (8192 in, 1024 out) | echokv-3.5bit-live-auto | 1,102 | 216,704 | 3.50 | 63,372 / 231,482 |

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 65,536 |  |  | 92 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-int4 | 195,072 |  |  | 93 of 96 | 0.02 / 0.10 | 1.41 ± 0.12 | +0.0009 ± 0.0011 |  | 4.00 |
| echokv-3.5bit-live-auto | 216,704 |  |  | 92 of 96 | 0.01 / 0.10 | 0.76 ± 0.06 | -0.0003 ± 0.0008 |  | 3.50 |
| echokv-3bit-live-auto | 243,712 |  |  | 92 of 96 | 0.08 / 0.10 | 1.46 ± 0.18 | +0.0009 ± 0.0008 |  | 3.00 |
