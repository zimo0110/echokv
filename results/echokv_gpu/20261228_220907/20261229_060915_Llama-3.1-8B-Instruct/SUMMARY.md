# EchoKV vs stock vLLM: 20261229_060915_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
b1dffbe5f478cf689db26e7c55d4ae585b1ff1c0
```

## A server that sets its own bits

600 requests per kind of work. KV tokens: what the cache holds (for EchoKV with changing bits: at the lowest).

| config | KV tokens | articles: tokens/s, bits, drift x 1000 | math and chat: tokens/s, bits, drift x 1000 | articles again: tokens/s, bits, drift x 1000 | all requests, s | preempted |
|---|---:|---:|---:|---:|---:|---:|
| stock | 65,536 | 9,399, -, 0.00 | 9,504, -, 0.00 | 9,406, -, 0.00 | 295 |  |
| echokv-int4 | FAILED (exit 1) |
| echokv-auto-low | 243,712 | 12,090, 4.70, 1.41 | 12,265, 4.68, 1.31 | 13,002, 4.69, 1.33 | 232 | 33 |
| echokv-auto | 216,704 | 12,473, 4.49, 1.52 | 12,864, 4.16, 1.59 | 13,588, 4.46, 1.62 | 223 | 62 |
| vllm-int4 | 246,720 | 10,667, -, 11.99 | 10,417, -, 14.32 | 11,838, -, 11.65 | 268 |  |
| echokv-4bit-live-auto | 195,072 | 12,537, 4.00, 1.80 | 12,268, 4.00, 1.55 | 12,856, 4.00, 1.61 | 232 | 596 |
| echokv-3.5bit-live-auto | 216,704 | 12,523, 3.50, 3.25 | 12,423, 3.50, 2.58 | 13,664, 3.50, 2.86 | 227 | 626 |
| vllm-turboquant4 | 185,088 | 6,755, -, 9.17 | 6,625, -, 11.43 | 7,047, -, 9.09 | 419 |  |
| echokv-auto-low-again | 243,712 | 12,137, 4.69, 1.52 | 12,508, 4.68, 1.37 | 12,931, 4.68, 1.34 | 229 | 33 |

Requests that drift more than 0.0015 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| echokv-auto-low | 28% (23-32%), first 43% | 23% (19-27%), first 17% | 28% (20-35%), first 40% | no |
| echokv-auto | 42% (36-47%), first 57% | 43% (39-46%), first 29% | 54% (43-65%), first 93% | no |
| vllm-int4 | 100% (100-100%), first 100% | 100% (100-100%), first 100% | 100% (100-100%), first 100% | no |
| echokv-4bit-live-auto | 73% (69-77%), first 56% | 41% (38-45%), first 50% | 53% (40-66%), first 77% | no |
| echokv-3.5bit-live-auto | 99% (99-100%), first 98% | 95% (93-97%), first 94% | 91% (81-98%), first 100% | no |
| vllm-turboquant4 | 100% (100-100%), first 100% | 100% (100-100%), first 100% | 100% (100-100%), first 100% | no |
| echokv-auto-low-again | 42% (37-47%), first 45% | 29% (25-33%), first 27% | 31% (21-40%), first 55% | no |

Requests that drift more than 0.002 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| echokv-auto-low | 5% (3-7%), first 24% | 8% (6-10%), first 2% | 5% (2-8%), first 8% | yes |
| echokv-auto | 8% (5-12%), first 31% | 16% (13-19%), first 5% | 19% (14-25%), first 44% | no |
| vllm-int4 | 100% (100-100%), first 100% | 100% (100-100%), first 100% | 100% (100-100%), first 100% | no |
| echokv-4bit-live-auto | 25% (22-29%), first 28% | 16% (13-18%), first 8% | 19% (13-26%), first 26% | no |
| echokv-3.5bit-live-auto | 93% (91-95%), first 91% | 73% (70-76%), first 77% | 77% (65-88%), first 96% | no |
| vllm-turboquant4 | 100% (100-100%), first 100% | 100% (100-100%), first 100% | 100% (100-100%), first 100% | no |
| echokv-auto-low-again | 9% (7-10%), first 25% | 10% (7-12%), first 4% | 5% (2-7%), first 14% | yes |

Requests that drift more than 0.003 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| echokv-auto-low | 0% (0-1%), first 2% | 2% (1-3%), first 0% | 0% (0-1%), first 2% | yes |
| echokv-auto | 1% (0-2%), first 6% | 3% (2-4%), first 1% | 2% (1-3%), first 8% | yes |
| vllm-int4 | 100% (100-100%), first 100% | 100% (100-100%), first 100% | 100% (100-100%), first 100% | no |
| echokv-4bit-live-auto | 2% (1-3%), first 3% | 2% (1-4%), first 1% | 2% (1-3%), first 4% | yes |
| echokv-3.5bit-live-auto | 49% (45-53%), first 52% | 23% (19-26%), first 23% | 37% (29-44%), first 49% | no |
| vllm-turboquant4 | 100% (100-100%), first 100% | 100% (100-100%), first 100% | 100% (100-100%), first 100% | no |
| echokv-auto-low-again | 1% (0-3%), first 2% | 1% (0-2%), first 0% | 0% (0-1%), first 1% | yes |

| the server's own checks | checks | their mean KL x 1000 | the same requests against stock | verdicts that agree |
|---|---:|---:|---:|---:|
| echokv-auto-low | 187 | 1.37 | 1.39 | 97% |
| echokv-auto | 95 | 1.57 | 1.59 | 97% |
| echokv-auto-low-again | 169 | 1.46 | 1.46 | 96% |
