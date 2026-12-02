# Edge regression: edge-06

Accuracy reference: `orgq8.jsonl`. Checks for N = 8 and 32: top-1 agreement >= 0.9, decisive top-1 flips (reference margin >= 0.5 logit) <= 0, nDCG@10 change >= -0.03; every request answered.
Latency comes from one session per configuration in a fixed order; published latency claims need ab_holdout.sh. Power and energy are board power (NVIDIA) or CPU + GPU + ANE (macOS powermetrics), and the device memory delta is device-wide.

| config | result | top-1 N8 / N32 | flips (decisive) | max abs dscore | dNDCG N8 / N32 | P50 / P95 N32 ms | P95 chg N32 | KV MiB | device delta or footprint MiB | W active | mJ/doc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| orgq8 | pass | - / - | - | - | - / - | 170.9 / 211.7 | - | - | - | - | - |
| locq8 | pass | 1.00 / 1.00 | 0 (0) | 0.0000 | +0.0000 / +0.0000 | 165.4 / 212.1 | +0.2% | - | - | - | - |
| locq8g6 | pass | 1.00 / 1.00 | 0 (0) | 0.2075 | -0.0015 / +0.0001 | 80.1 / 137.1 | -35.3% | - | - | - | - |
| q4km | FAIL | 0.95 / 1.00 | 1 (1) | 0.5920 | -0.0055 / +0.0052 | 175.6 / 212.2 | +0.2% | - | - | - | - |
| q4kmctl | pass | 1.00 / 1.00 | 0 (0) | 0.5438 | -0.0024 / +0.0051 | 181.5 / 221.8 | +4.8% | - | - | - | - |

## Failed checks

- q4km: N=8: 1 decisive top-1 flips > 0
