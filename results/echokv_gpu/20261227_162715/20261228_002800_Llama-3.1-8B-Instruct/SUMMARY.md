# EchoKV vs stock vLLM: 20261228_002800_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
77c2d39c134643420b4f756637ceb82a73077283
```

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 65,536 |  |  | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-int4 | 195,072 |  |  | 96 of 96 | 0.05 / 0.08 | 2.49 ± 0.09 | +0.0041 ± 0.0011 |  | 4.00 |
| echokv-3bit | 243,712 |  |  | 96 of 96 | 0.28 / 0.52 | 2.69 ± 0.20 | +0.0041 ± 0.0012 |  | 3.00 |
| echokv-3bit-live | 243,712 |  |  | 95 of 96 | 0.02 / 0.41 | 1.69 ± 0.17 | +0.0007 ± 0.0013 |  | 3.00 |
| echokv-3.5bit | 216,704 |  |  | 96 of 96 | 0.11 / 0.12 | 1.44 ± 0.09 | +0.0018 ± 0.0011 |  | 3.51 |
| echokv-3.5bit-live | 216,704 |  |  | 96 of 96 | 0.01 / 0.10 | 1.16 ± 0.11 | +0.0000 ± 0.0010 |  | 3.50 |
| echokv-2.5bit-live | 278,336 |  |  | 96 of 96 | 0.03 / 0.08 | 3.84 ± 0.93 | +0.0034 ± 0.0018 |  | 2.51 |
