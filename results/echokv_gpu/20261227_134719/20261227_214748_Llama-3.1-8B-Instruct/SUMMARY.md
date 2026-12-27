# EchoKV vs stock vLLM: 20261227_214748_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
91cb4c552169b300168180c1aec65e0045e24164
```

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 65,536 | 77.9% | 0 / 0 | 64 of 64 | 0.00 ± 0.00 | +0.0000 ± 0.0000 | 6.66 |  |
| echokv-int4 | 195,072 | 76.4% | 13 / 21 | 64 of 64 | 3.90 ± 0.18 | +0.0032 ± 0.0013 | 7.49 | 4.00 |
| echokv-4bit | 195,072 | 75.4% | 11 / 24 | 62 of 64 | 4.97 ± 0.43 | +0.0053 ± 0.0013 | 7.47 | 4.01 |
| echokv-3.5bit | 216,704 | 77.0% | 19 / 24 | 61 of 64 | 7.68 ± 0.58 | +0.0095 ± 0.0016 | 7.70 | 3.49 |
| echokv-3bit | 243,712 | 77.0% | 17 / 22 | 57 of 64 | 12.83 ± 0.77 | +0.0185 ± 0.0023 | 7.78 | 3.01 |
