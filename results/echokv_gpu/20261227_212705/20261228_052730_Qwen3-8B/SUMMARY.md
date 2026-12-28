# EchoKV vs stock vLLM: 20261228_052730_Qwen3-8B

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
5539ec4504061975fd27e89fc5d86b189e3ee090
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 256 x (1024 in, 1024 out) | echokv-3.5bit-live-qwen3 | 4,940 | 190,912 | 3.49 | 126,553 / 176,688 |
| 64 x (8192 in, 1024 out) | echokv-3.5bit-live-qwen3 | 1,006 | 190,912 | 3.49 | 85,903 / 127,125 |

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 58,240 |  |  | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-3.5bit-live-qwen3 | 190,912 |  |  | 96 of 96 | 0.01 / 0.00 | 2.22 ± 0.16 | +0.0010 ± 0.0022 |  | 3.51 |
| echokv-3.5bit-qwen3 | 190,912 |  |  | 96 of 96 | 0.01 / 0.00 | 2.16 ± 0.16 | +0.0016 ± 0.0017 |  | 3.49 |
