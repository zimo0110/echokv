# EchoKV vs stock vLLM: 20261231_034422_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
20a5695734a952728cf0d58f56400c05ada4667f
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 64 x (8192 in, 1024 out), 8 GiB | stock | 634 (1.00x) | 65,536 (1.00x) |  |  |
| 64 x (8192 in, 1024 out), 8 GiB | vllm-fp8 | 1,057 (1.67x) | 131,072 (2.00x) |  |  |
| 64 x (8192 in, 1024 out), 8 GiB | echokv-int4 | 1,096 (1.73x) | 195,072 (2.98x) | 4.00 | 0 / 0 |
| 192 x (8192 in, 1024 out), 40 GiB | stock | 1,222 (1.00x) | 327,680 (1.00x) |  |  |
| 192 x (8192 in, 1024 out), 40 GiB | vllm-fp8 | 1,837 (1.50x) | 655,360 (2.00x) |  |  |
| 192 x (8192 in, 1024 out), 40 GiB | echokv-int4 | 1,538 (1.26x) | 1,031,360 (3.15x) | 4.00 | 0 / 0 |
