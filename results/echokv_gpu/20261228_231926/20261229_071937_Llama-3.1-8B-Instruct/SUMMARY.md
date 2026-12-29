# EchoKV vs stock vLLM: 20261229_071937_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
a0a8df9e105da964ca31bd5fbab1d4b9ba35e7b7
```

## A server that sets its own bits

260 requests per kind of work. KV tokens: what the cache holds (for EchoKV with changing bits: at the lowest).

| config | KV tokens | articles: tokens/s, bits, drift x 1000 | math and chat: tokens/s, bits, drift x 1000 | articles again: tokens/s, bits, drift x 1000 | all requests, s | preempted |
|---|---:|---:|---:|---:|---:|---:|
| stock | 65,536 | 9,850, -, 0.00 | 9,428, -, 0.00 | 9,625, -, 0.00 | 130 |  |
| echokv-auto-low | 249,792 | 11,644, 4.21, 1.07 | 12,107, 3.93, 1.40 | 13,325, 4.56, 0.76 | 110 | 120 |

Requests that drift more than 0.0015 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| echokv-auto-low | 11% (2-24%), first 40% | 28% (24-33%), first 8% | 2% (0-4%), first 19% | no |

Requests that drift more than 0.002 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| echokv-auto-low | 3% (0-6%), first 12% | 9% (4-14%), first 4% | 0% (0-0%), first 6% | yes |

Requests that drift more than 0.003 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| echokv-auto-low | 2% (0-4%), first 1% | 2% (1-4%), first 0% | 0% (0-0%), first 1% | yes |

| the server's own checks | checks | their mean KL x 1000 | the same requests against stock | verdicts that agree |
|---|---:|---:|---:|---:|
| echokv-auto-low | 150 | 1.20 | 1.20 | 96% |
