# EchoKV vs stock vLLM: 20261228_040028_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
f8b3a159c902a32dd12a4db6ed4d66f510a13860
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 256 x (1024 in, 1024 out) | echokv-3.5bit-live | 5,976 | 216,704 | 3.50 | 102,982 / 156,096 |
| 64 x (8192 in, 1024 out) | echokv-3.5bit-live | 1,086 | 216,704 | 3.51 | 73,608 / 145,491 |

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 65,536 |  |  | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-3.5bit-live | 216,704 |  |  | 96 of 96 | 0.16 / 0.07 | 1.29 ± 0.10 | +0.0011 ± 0.0009 |  | 3.51 |
| echokv-3.5bit | 216,704 |  |  | 96 of 96 | 0.16 / 0.08 | 1.40 ± 0.10 | +0.0010 ± 0.0009 |  | 3.51 |
