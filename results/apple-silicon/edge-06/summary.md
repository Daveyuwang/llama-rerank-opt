# Edge regression: m5-edge-06

Accuracy reference: `~/llama-rerank-opt/results/quant/matrix/c1/stock.jsonl`. Checks for N = 8 and 32: top-1 agreement >= 0.9, decisive top-1 flips (reference margin >= 0.5 logit) <= 0, nDCG@10 change >= -0.03; every request answered.
Latency comes from one session per configuration in a fixed order; published latency claims need ab_holdout.sh. Power and energy are board power (NVIDIA) or CPU + GPU + ANE (macOS powermetrics), and the device memory delta is device-wide.

| config | result | top-1 N8 / N32 | flips (decisive) | max abs dscore | dNDCG N8 / N32 | P50 / P95 N32 ms | P95 chg N32 | KV MiB | device delta or footprint MiB | W active | mJ/doc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metal-stock-f16 | pass | 1.00 / 1.00 | 0 (0) | 0.0160 | -0.0000 / +0.0000 | 1282.2 / 1533.4 | - | - | - | - | - |
| metal-patch-f16 | pass | 1.00 / 1.00 | 0 (0) | 0.0215 | -0.0000 / +0.0000 | 654.3 / 1299.0 | - | - | - | - | - |
| metal-stock-q8 | pass | 1.00 / 1.00 | 0 (0) | 0.0519 | +0.0016 / +0.0016 | 1398.6 / 1700.6 | - | - | - | - | - |
| metal-patch-q8 | pass | 1.00 / 1.00 | 0 (0) | 0.0500 | +0.0016 / +0.0016 | 686.0 / 1313.2 | - | - | - | - | - |
| metal-patch-q8kv | pass | 1.00 / 1.00 | 0 (0) | 0.0912 | -0.0009 / +0.0002 | 743.0 / 1422.2 | - | - | - | - | - |
| metal-patch-q4km | FAIL | 0.90 / 0.95 | 3 (2) | 0.5413 | +0.0144 / +0.0079 | 750.0 / 1428.4 | - | - | - | - | - |
| metal-patch-q4ctl | pass | 0.95 / 1.00 | 1 (0) | 0.5440 | +0.0164 / +0.0148 | 754.1 / 1445.8 | - | - | - | - | - |
| metal-patch-iq4xs | FAIL | 0.90 / 0.95 | 3 (2) | 0.7916 | +0.0325 / +0.0276 | 738.0 / 1427.8 | - | - | - | - | - |
| cpu-patch-q8 | pass | 0.95 / 1.00 | 1 (0) | 0.1371 | +0.0197 / +0.0019 | 6036.2 / 11601.5 | - | - | - | - | - |

## Failed checks

- metal-patch-q4km: N=8: 1 decisive top-1 flips > 0; N=32: 1 decisive top-1 flips > 0
- metal-patch-iq4xs: N=8: 1 decisive top-1 flips > 0; N=32: 1 decisive top-1 flips > 0
