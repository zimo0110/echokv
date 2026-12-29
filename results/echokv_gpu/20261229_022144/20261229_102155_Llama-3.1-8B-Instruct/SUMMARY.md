# EchoKV vs stock vLLM: 20261229_102155_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
98f95337323324203c80a4dc36eb43fe30411c8c
```

## A server that sets its own bits

260 requests per kind of work. KV tokens: what the cache holds (for EchoKV with changing bits: at the lowest).

| config | KV tokens | articles: tokens/s, bits, drift x 1000 | math and chat: tokens/s, bits, drift x 1000 | articles again: tokens/s, bits, drift x 1000 | all requests, s | preempted |
|---|---:|---:|---:|---:|---:|---:|
| stock | 65,536 | 10,139, -, 0.00 | 9,866, -, 0.00 | 10,035, -, 0.00 | 125 |  |
| vllm-fp8 | 131,072 | 14,630, -, 6.27 | 13,686, -, 7.05 | 15,200, -, 6.83 | 90 |  |

Requests that drift more than 0.0015 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| vllm-fp8 | 100% (100-100%), first 100% | 100% (100-100%), first 100% | 100% (100-100%), first 100% | no |

Requests that drift more than 0.002 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| vllm-fp8 | 100% (100-100%), first 100% | 100% (100-100%), first 100% | 100% (100-100%), first 100% | no |

Requests that drift more than 0.003 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| vllm-fp8 | 99% (98-100%), first 100% | 100% (100-100%), first 100% | 100% (100-100%), first 100% | no |

