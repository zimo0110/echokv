# EchoKV vs stock vLLM: 20261228_010625_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
764ac3aa6f39618fd474830a507d0db9702db6a5
 M evaluation/serving/echokv_common.py
?? echokv_vllm/score_tables/diag.npz
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 256 x (1024 in, 1024 out) | echokv-3.5bit | 6,069 (1.71x) | 216,704 (3.31x) | 3.51 | 119,494 / 190,131 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit-diag | 5,905 (1.66x) | 216,704 (3.31x) | 3.49 | 147,346 / 204,338 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit-live-prompts | 6,030 (1.70x) | 216,704 (3.31x) | 3.51 | 180,782 / 221,930 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit-live | 5,831 (1.64x) | 216,704 (3.31x) | 3.50 | 191,891 / 226,161 |
| 256 x (1024 in, 1024 out) | stock | 3,548 (1.00x) | 65,536 (1.00x) |  |  |
