# EchoKV vs stock vLLM: 20261228_025042_Qwen3-8B

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
4784ffcd3131f213cc6aaab1e26f8a2aa42e34aa
 M evaluation/quality_contract/budget.py
```

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 58,240 |  |  | 96 of 96 | 0.00 / 0.00 | 0.00 ± 0.00 | +0.0000 ± 0.0000 |  |  |
| echokv-3.5bit-live-qwen3 | 190,912 |  |  | 96 of 96 | 0.01 / 0.00 | 2.27 ± 0.29 | +0.0013 ± 0.0016 |  | 3.51 |
| echokv-3bit-live-qwen3 | 214,656 |  |  | 96 of 96 | 0.67 / 0.01 | 5.36 ± 0.88 | +0.0033 ± 0.0039 |  | 3.00 |
