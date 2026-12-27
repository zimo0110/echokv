# EchoKV vs stock vLLM: 20261227_074203_Llama-3.1-8B-Instruct

```
index, name, memory.total [MiB], driver_version
0, NVIDIA H100 80GB HBM3, 81559 MiB, 620.70.10
```

```
5bacff1faeefaf359149bc255659062224ff8d3f
```

## Throughput (x stock; higher is better)

| workload | config | output tok/s | KV tokens |
|---|---|---|---|
| 256 x (1024 in, 1024 out) | stock | 3,530 (1.00x) | 65,536 (1.00x) |
| 256 x (1024 in, 1024 out) | echokv-int4 | 5,356 (1.52x) | 195,072 (2.98x) |
| 256 x (1024 in, 1024 out) | echokv-live-mem6 | 5,136 (1.45x) | 139,456 (2.13x) |

## Serving (x stock at the same number of users)

| workload | config | users | tok/s | TTFT p50 ms | TPOT p50 ms | E2E p50 ms | E2E p99 ms | cache hits |
|---|---|---|---|---|---|---|---|---|
| 8K random | stock | 16 | 463 (1.00x) | 4,794 (1.00x) | 12 (1.00x) | 7,877 (1.00x) | 11,262 (1.00x) |  |
| 8K random | echokv-int4 | 16 | 614 (1.33x) | 1,316 (0.27x) | 21 (1.72x) | 6,638 (0.84x) | 9,178 (0.81x) |  |
| 8K random | echokv-live-mem6 | 16 | 615 (1.33x) | 1,306 (0.27x) | 21 (1.72x) | 6,616 (0.84x) | 9,121 (0.81x) |  |

At 8 GiB stock's cache holds about 65K tokens and EchoKV INT4's about 195K. The larger prefix set fits only EchoKV's (chosen to show capacity); the smaller one fits both.

## Profile, 64 x (1K in, 128 out)

| config | wall s | GPU busy s | top kernels, ms |
|---|---|---|---|
| stock | 3.6 | 3.5 | nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coo 691; void cutlass::device_kernel<flash::enabl 526; nvjet_sm90_tst_320x128_64x3_1x2_h_bz_coo 373; nvjet_sm90_tst_224x64_64x5_2x1_v_bz_TNN 320; nvjet_sm90_tst_128x8_64x12_2x1_v_bz_TNT 318 |
| echokv-int4 | 2.9 | 2.8 | nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coo 617; _decode_kernel 436; nvjet_sm90_tst_320x128_64x3_1x2_h_bz_coo 334; nvjet_sm90_tst_224x64_64x5_2x1_v_bz_TNN 326; nvjet_sm90_tst_64x64_64x13_2x1_v_bz_spli 173 |
| echokv-live-mem6 | 2.9 | 2.8 | nvjet_sm90_tst_192x192_64x4_2x1_v_bz_coo 619; _decode_kernel 433; nvjet_sm90_tst_320x128_64x3_1x2_h_bz_coo 335; nvjet_sm90_tst_224x64_64x5_2x1_v_bz_TNN 325; nvjet_sm90_tst_64x64_64x13_2x1_v_bz_spli 173 |

## WikiText NLL (nats per token; lower is better)

| context | config | NLL | vs stock |
|---|---|---|---|
| 2K | stock | 1.8860 | +0.0000 |
| 2K | int8 | 1.8853 | -0.0006 |
| 2K | int4 | 1.8910 | +0.0050 |
| 2K | tau=0.003,mem=6 | 1.8862 | +0.0002 |
| 2K | tau=0.01,mem=6 | 1.8910 | +0.0050 |
| 8K | stock | 1.8352 | +0.0000 |
| 8K | int8 | 1.8353 | +0.0001 |
| 8K | int4 | 1.8401 | +0.0049 |
| 8K | tau=0.003,mem=6 | 1.8354 | +0.0003 |
| 8K | tau=0.01,mem=6 | 1.8401 | +0.0049 |
