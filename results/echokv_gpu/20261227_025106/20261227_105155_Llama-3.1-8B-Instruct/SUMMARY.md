# EchoKV vs stock vLLM: 20261227_105155_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
3d640d9d7326f8e67792b3442bc29efb43e998fd
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens | bits at the end | blocks shrunk to INT4 / INT2, all layers |
|---|---|---|---|---|---|
| 256 x (1024 in, 1024 out) | echokv-shrink-mem6 | 4,910 | 139,456 | 6.00 | 184,608 / 0 |
| 256 x (1024 in, 1024 out) | echokv-shrink-mem6 (old shrinking) | 3,422 | 139,456 |  | 0 / 155,648 |
