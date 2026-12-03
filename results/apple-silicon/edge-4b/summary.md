# Edge regression: m5-edge-4b

Accuracy reference: `metal-stock-4b-q8.jsonl`. Checks for N = 8 and 32: top-1 agreement >= 0.9, decisive top-1 flips (reference margin >= 0.5 logit) <= 0, nDCG@10 change >= -0.03; every request answered.
Latency comes from one session per configuration in a fixed order; published latency claims need ab_holdout.sh. Power and energy are board power (NVIDIA) or CPU + GPU + ANE (macOS powermetrics), and the device memory delta is device-wide.

| config | result | top-1 N8 / N32 | flips (decisive) | max abs dscore | dNDCG N8 / N32 | P50 / P95 N32 ms | P95 chg N32 | KV MiB | device delta or footprint MiB | W active | mJ/doc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| metal-stock-4b-q8 | pass | - / - | - | - | - / - | 11891.3 / 14274.4 | - | - | - | - | - |
| metal-patch-4b-q8 | pass | 1.00 / 1.00 | 0 (0) | 0.0012 | +0.0000 / +0.0000 | 4314.2 / 9070.1 | -36.5% | - | - | - | - |
| metal-patch-4b-q4km | FAIL | 0.95 / 1.00 | 1 (1) | 0.2484 | +0.0005 / +0.0000 | 5543.6 / 10682.9 | -25.2% | - | - | - | - |
| metal-patch-4b-q4km-q8kv | FAIL | 0.95 / 1.00 | 1 (1) | 0.2387 | +0.0002 / +0.0000 | 5691.5 / 10746.6 | -24.7% | - | - | - | - |

## Failed checks

- metal-patch-4b-q4km: N=8: 1 decisive top-1 flips > 0
- metal-patch-4b-q4km-q8kv: N=8: 1 decisive top-1 flips > 0
