# EchoKV vs stock vLLM: 20261228_091717_Qwen3-8B

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
e56d5cb6e9edb67b170d382df502cdbb03c74a60
```

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 58,240 |  |  | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-int4 | 171,840 |  |  | 96 of 96 | 0.01 / 0.12 | 3.14 ± 0.24 | -0.0014 ± 0.0021 |  | 4.00 |
| echokv-3.5bit-live-auto | 190,912 |  |  | 96 of 96 | 0.01 / 0.11 | 2.49 ± 0.24 | +0.0012 ± 0.0021 |  | 3.49 |
| echokv-3bit-live-auto | 214,656 |  |  | 96 of 96 | 0.00 / 0.12 | 4.55 ± 0.58 | +0.0010 ± 0.0025 |  | 3.00 |
