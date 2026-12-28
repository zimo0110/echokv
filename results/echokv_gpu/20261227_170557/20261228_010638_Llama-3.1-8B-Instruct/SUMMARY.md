# EchoKV vs stock vLLM: 20261228_010638_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
764ac3aa6f39618fd474830a507d0db9702db6a5
 M evaluation/serving/echokv_common.py
?? echokv_vllm/score_tables/diag.npz
```

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 65,536 |  |  | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-3.5bit-live-prompts | 216,704 |  |  | 96 of 96 | 0.01 / 0.03 | 1.19 ± 0.12 | -0.0004 ± 0.0011 |  | 3.50 |
| echokv-3bit-live-prompts | 243,712 |  |  | 95 of 96 | 0.02 / 0.28 | 1.71 ± 0.19 | +0.0006 ± 0.0012 |  | 3.00 |
| echokv-3.5bit-live | 216,704 |  |  | 96 of 96 | 0.01 / 0.03 | 1.15 ± 0.12 | -0.0000 ± 0.0010 |  | 3.50 |
