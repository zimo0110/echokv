# EchoKV vs stock vLLM: 20261229_093134_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
8b57f83f070cde2a610b4ac5061182fe262d839b
```

## Answers with a full cache

| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| echokv-auto | 195,072 | 77.9% |  | 96 of 96 |  |  |  | 6.83 | 3.51 |
| vllm-int4 | 246,720 | 75.6% |  | 94 of 96 |  |  |  | 3.56 |  |

## A server that sets its own bits

800 requests per kind of work. KV tokens: what the cache holds (for EchoKV with changing bits: at the lowest).

| config | KV tokens | articles: tokens/s, bits, drift x 1000 | math and chat: tokens/s, bits, drift x 1000 | articles again: tokens/s, bits, drift x 1000 | all requests, s | preempted |
|---|---:|---:|---:|---:|---:|---:|
| stock | 65,536 | 9,294, -, 0.00 | 9,362, -, 0.00 | 9,412, -, 0.00 | 396 |  |
| echokv-int4 | 195,072 | 12,987, -, 2.98 | 13,023, -, 3.33 | 13,333, -, 3.12 | 288 |  |
| echokv-auto | 216,704 | 12,445, 4.04, 1.51 | 12,443, 3.87, 1.47 | 12,805, 3.94, 1.67 | 302 | 471 |
| echokv-auto-low | 243,712 | 11,585, 4.10, 1.16 | 11,526, 4.18, 0.99 | 11,902, 4.20, 1.06 | 319 | 378 |
| echokv-4bit-live-auto | 195,072 | 12,394, 4.00, 1.80 | 12,360, 4.00, 1.59 | 12,597, 4.00, 1.65 | 302 | 809 |

Requests that drift more than 0.0015 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| echokv-int4 | 100% (100-100%), first 100% | 100% (99-100%), first 99% | 100% (99-100%), first 100% | no |
| echokv-auto | 42% (32-53%), first 58% | 36% (32-40%), first 3% | 56% (47-66%), first 68% | no |
| echokv-auto-low | 12% (8-16%), first 45% | 8% (6-9%), first 7% | 8% (6-11%), first 47% | yes |
| echokv-4bit-live-auto | 70% (66-73%), first 55% | 47% (43-50%), first 48% | 58% (48-68%), first 72% | no |

Requests that drift more than 0.002 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| echokv-int4 | 97% (95-98%), first 93% | 96% (94-97%), first 91% | 96% (94-97%), first 96% | no |
| echokv-auto | 15% (10-20%), first 32% | 10% (8-12%), first 1% | 22% (16-28%), first 18% | no |
| echokv-auto-low | 4% (2-5%), first 22% | 2% (2-4%), first 3% | 0% (0-1%), first 4% | yes |
| echokv-4bit-live-auto | 25% (21-28%), first 31% | 15% (13-17%), first 17% | 19% (15-23%), first 24% | no |

Requests that drift more than 0.003 nats per token: second half of each phase (90% interval), and the first 100 requests after the change

| config | articles | math and chat | articles again | at most 15% everywhere |
|---|---:|---:|---:|---:|
| echokv-int4 | 37% (31-43%), first 33% | 54% (51-58%), first 57% | 37% (32-42%), first 33% | no |
| echokv-auto | 2% (1-4%), first 7% | 2% (1-4%), first 0% | 3% (2-5%), first 0% | yes |
| echokv-auto-low | 0% (0-1%), first 6% | 0% (0-1%), first 0% | 0% (0-1%), first 0% | yes |
| echokv-4bit-live-auto | 3% (2-5%), first 7% | 2% (1-4%), first 9% | 3% (1-4%), first 1% | yes |

| the server's own checks | checks | their mean KL x 1000 | the same requests against stock | verdicts that agree |
|---|---:|---:|---:|---:|
| echokv-auto | 155 | 1.39 | 1.40 | 99% |
| echokv-auto-low | 358 | 1.09 | 1.10 | 99% |
