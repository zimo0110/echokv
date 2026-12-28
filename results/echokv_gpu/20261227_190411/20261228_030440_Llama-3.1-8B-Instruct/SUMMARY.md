# EchoKV vs stock vLLM: 20261228_030440_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
efda97e3bdc4e6baa2f75ec146f587f858098529
```

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 65,536 |  |  | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-3.5bit-live | 216,704 |  |  | 96 of 96 | 0.04 / 0.02 | 1.37 ± 0.16 | +0.0007 ± 0.0010 |  | 3.51 |
| echokv-3bit-live | 243,712 |  |  | 96 of 96 | 0.19 / 0.38 | 2.30 ± 0.32 | +0.0012 ± 0.0013 |  | 3.01 |
