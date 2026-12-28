# EchoKV vs stock vLLM: 20261228_012405_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
e2d2b01a2b75b4b02146fa18754b8d94af633bc4
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 256 x (1024 in, 1024 out) | stock | 3,450 (1.00x) | 65,536 (1.00x) |  |  |
| 256 x (1024 in, 1024 out) | echokv-int4 | 5,319 (1.54x) | 195,072 (2.98x) | 4.00 | 0 / 0 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit | 5,997 (1.74x) | 216,704 (3.31x) | 3.49 | 119,839 / 190,735 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit-live | 5,901 (1.71x) | 216,704 (3.31x) | 3.51 | 180,384 / 221,873 |
| 256 x (1024 in, 1024 out) | echokv-3bit-live | 5,876 (1.70x) | 243,712 (3.72x) | 3.00 | 136,950 / 239,555 |
| 64 x (8192 in, 1024 out) | stock | 617 (1.00x) | 65,536 (1.00x) |  |  |
| 64 x (8192 in, 1024 out) | echokv-int4 | 1,101 (1.78x) | 195,072 (2.98x) | 4.00 | 0 / 0 |
| 64 x (8192 in, 1024 out) | echokv-3.5bit | 1,083 (1.76x) | 216,704 (3.31x) | 3.50 | 73,442 / 192,476 |
| 64 x (8192 in, 1024 out) | echokv-3.5bit-live | 1,071 (1.74x) | 216,704 (3.31x) | 3.50 | 116,845 / 238,773 |
| 64 x (8192 in, 1024 out) | echokv-3bit-live | 1,071 (1.74x) | 243,712 (3.72x) | 3.00 | 78,351 / 249,797 |
