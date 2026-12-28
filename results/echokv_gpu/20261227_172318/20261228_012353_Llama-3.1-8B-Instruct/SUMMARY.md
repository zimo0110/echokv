# EchoKV vs stock vLLM: 20261228_012353_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
e2d2b01a2b75b4b02146fa18754b8d94af633bc4
```

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 65,536 | 77.3% | 0 / 0 | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 | 6.62 |  |
| echokv-int4 | 195,072 | 76.4% | 18 / 23 | 96 of 96 | 0.05 / 0.03 | 2.43 ± 0.09 | +0.0040 ± 0.0011 | 7.48 | 4.00 |
| echokv-3.5bit-live | 216,704 | 76.0% | 8 / 15 | 96 of 96 | 0.01 / 0.03 | 1.17 ± 0.12 | +0.0002 ± 0.0011 | 7.53 | 3.49 |
| echokv-3bit-live | 243,712 | 77.0% | 12 / 14 | 95 of 96 | 0.01 / 0.27 | 1.75 ± 0.20 | +0.0008 ± 0.0012 | 7.60 | 3.00 |
