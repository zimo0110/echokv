# EchoKV vs stock vLLM: 20261227_222956_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
68e246ea7f0bcbafad044923cf3be7fb36250491
```

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 65,536 | 77.5% | 0 / 0 | 64 of 64 | 0.00 ± 0.00 | +0.0000 ± 0.0000 | 6.50 |  |
| echokv-int4 | 195,072 | 76.4% | 17 / 23 | 64 of 64 | 2.50 ± 0.10 | +0.0037 ± 0.0012 | 7.48 | 4.00 |
| echokv-4bit | 195,072 | 77.9% | 14 / 12 | 64 of 64 | 0.90 ± 0.05 | +0.0005 ± 0.0008 | 7.45 | 3.99 |
| echokv-3.5bit | 216,704 | 77.1% | 13 / 15 | 64 of 64 | 1.39 ± 0.09 | +0.0015 ± 0.0010 | 7.68 | 3.50 |
| echokv-3bit | 243,712 | 76.4% | 13 / 19 | 63 of 64 | 2.67 ± 0.19 | +0.0044 ± 0.0013 | 7.84 | 3.01 |
