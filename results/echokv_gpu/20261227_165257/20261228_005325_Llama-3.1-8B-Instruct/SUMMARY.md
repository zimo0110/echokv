# EchoKV vs stock vLLM: 20261228_005325_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
77c2d39c134643420b4f756637ceb82a73077283
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 256 x (1024 in, 1024 out) | stock | 3,445 (1.00x) | 65,536 (1.00x) |  |  |
| 256 x (1024 in, 1024 out) | echokv-int4 | 5,324 (1.55x) | 195,072 (2.98x) | 4.00 | 0 / 0 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit | 5,992 (1.74x) | 216,704 (3.31x) | 3.50 | 119,385 / 190,510 |
| 256 x (1024 in, 1024 out) | echokv-3.5bit-live | 5,766 (1.67x) | 216,704 (3.31x) | 3.50 | 191,121 / 225,270 |
| 256 x (1024 in, 1024 out) | echokv-3bit | 5,959 (1.73x) | 243,712 (3.72x) | 3.00 | 59,935 / 198,787 |
| 256 x (1024 in, 1024 out) | echokv-3bit-live | 5,736 (1.67x) | 243,712 (3.72x) | 3.00 | 156,096 / 253,526 |
| 64 x (8192 in, 1024 out) | stock | 619 (1.00x) | 65,536 (1.00x) |  |  |
| 64 x (8192 in, 1024 out) | echokv-int4 | 1,095 (1.77x) | 195,072 (2.98x) | 4.00 | 0 / 0 |
| 64 x (8192 in, 1024 out) | echokv-3.5bit | 1,077 (1.74x) | 216,704 (3.31x) | 3.50 | 72,462 / 173,088 |
| 64 x (8192 in, 1024 out) | echokv-3.5bit-live | 1,036 (1.67x) | 216,704 (3.31x) | 3.51 | 144,256 / 238,653 |
| 64 x (8192 in, 1024 out) | echokv-3bit | 1,078 (1.74x) | 243,712 (3.72x) | 3.00 | 53,918 / 152,932 |
| 64 x (8192 in, 1024 out) | echokv-3bit-live | 1,037 (1.68x) | 243,712 (3.72x) | 3.01 | 102,689 / 254,623 |
