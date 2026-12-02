# Edge regression: edge-4b

Accuracy reference: `org4b.jsonl`. Checks for N = 8 and 32: top-1 agreement >= 0.9, decisive top-1 flips (reference margin >= 0.5 logit) <= 0, nDCG@10 change >= -0.03; every request answered.
Latency comes from one session per configuration in a fixed order; published latency claims need ab_holdout.sh. Power and energy are board power (NVIDIA) or CPU + GPU + ANE (macOS powermetrics), and the device memory delta is device-wide.

| config | result | top-1 N8 / N32 | flips (decisive) | max abs dscore | dNDCG N8 / N32 | P50 / P95 N32 ms | P95 chg N32 | KV MiB | device delta or footprint MiB | W active | mJ/doc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| org4b | pass | - / - | - | - | - / - | 642.5 / 776.9 | - | - | - | - | - |
| loc4b | pass | 1.00 / 1.00 | 0 (0) | 0.0221 | +0.0015 / -0.0000 | 622.2 / 747.9 | -3.7% | - | - | - | - |
