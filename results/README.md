# Recorded results

The five-patch benchmarks ran on llama.cpp b94959a. The standalone prefix-capacity comparison used 4663f9c.
Both used an RTX 5080 under WSL2. Server
names: `stock` is the base; `all` is patches 0001 to 0004; `graph` is patches 0001 to 0005; `server` is 0001 and
0002; `cuda` is 0003 and 0004; `wt` is 0004 alone; `vllm` is vLLM 0.34.0 with its default prefix caching and
`vllm-noapc` without it. For the kernel
A/B, `stock` carries the test part of 0003. The kernel and prefill results were measured with an earlier version of
0001, which neither `test-backend-ops` nor `llama-bench` runs. The section numbers refer to `docs/report.md`.

| Path | Content | Report |
| --- | --- | --- |
| `ab-holdout/runs/` | pooled held-out runs of stock, all, server, cuda and vllm: one JSON line per request (query id, N, latency in ms, score per candidate, nDCG@10, round, workload hash) | 4.1 to 4.3 |
| `ab-holdout/ab-*.json` | `scripts/ab_compare.py` summaries: each server against stock, and all against vllm | 4.1 to 4.3 |
| `ab-holdout/log.txt` | console output of the A/B, with the prompt tokens processed per session | 4.1 |
| `ab-holdout/prompt-tokens-n32.txt` | prompt tokens processed in one round of N=32 requests | 4.1 |
| `ab-holdout/n1-only.txt` | single-document requests only, 4 sessions of 20 rounds: stock against cuda, all and server | 4.1 |
| `configs/` | A/B summaries of other configurations: `-ub 512`, the server defaults, split KV, vLLM without prefix caching | 4.3, 4.5 |
| `model-4b/` | A/B summaries with Qwen3-Reranker-4B | 4.4 |
| `openloop/` | open loop of stock and all, one JSON line per arrival rate | 4.6 |
| `mixed/` | mixed load of stock and all, one file per server, N=8 rate and request size; `log.txt` has the table | 4.7 |
| `kernel/` | FA kernel A/B: `fa-kernel.log` has one line per run (build, repetition, K/V length, queries, sequences, prefix, us per run), `summary.txt` the table | 4.8 |
| `prefill/` | llama-bench prefill of stock, wt and all with `-ub 2048` and `-ub 512`: one JSON line per build, round and prompt length; the `.txt` files have the tables | 4.9 |
| `profile/` | Nsight Systems timeline summaries (`*.nsys.{txt,json}`), matched no-profiler client timings (`noprof_*.client.jsonl`), Phase 2 bucketed replay trace (`nsys_llama_p2_buckets.*`), and FA per-kernel breakdown (`fa_nsys_breakdown.txt`) | 4.10 |
| `cuda-graph/` | held-out A/B of `all` (0001 to 0004) vs `graph` (0001 to 0005) (`ab-all-graph.json`, `all.jsonl`, `graph.jsonl`, `log.txt`) and cross-checks against recorded `stock` and `vllm` (`ab-stock-graph.json`, `ab-graph-vllm.json`, `cross-compare.txt`) | 4.11 |
| [graph-tail/](graph-tail/) | Six three-way development sessions and four holdout sessions. Each archive includes raw requests, server logs, summaries and launch settings. Each JSON report includes per-session APIBank N=8 tails and query-bootstrap comparisons. | 4.12 |
| [graph-mixed-load/](graph-mixed-load/) | Concurrent 8- and 32-document requests with four patches, five patches with padding off, and five with padding on. The archive contains scheduled arrivals, dispatch and completion times, response errors, server logs and launch settings. | 4.13 |
| [tool-agent/](tool-agent/) | Direct tool calling, stock reranking and five-patch reranking on the same 16 tasks. Each cache setting has a summary and an archive with per-attempt calls and answers, GPU memory samples, server logs and settings. | [Agent results](../docs/tool-agent.md#results-on-the-rtx-5080) |
| `tests/` | summary lines of the FA tests and the server tests (`server-tests-graph.txt` is the five-patch build); `score-batching.txt` has the score changes that batching causes in stock and with the patches | 6 |
| [prefix-capacity/](prefix-capacity/README.md) | Stock and standalone patch 0001 at three shared KV sizes, with a matched outcome for each scheduled request | [Per-request results and replay](prefix-capacity/README.md) |

In the A/B summaries, `a_*` is the first server and `b_*` the second; `p95_change` and `throughput_change` are
fractions, `p95_change_ci` is the 95% bootstrap interval of the P95 change, and `ndcg_delta` is null for N=1, which
has no ranking.

To recompute the padding confirmation from its raw requests, use a fresh output directory.

```sh
mkdir -p runs/graph-tail-replay
tar -xzf results/graph-tail/holdout.tar.gz -C runs/graph-tail-replay
python3 scripts/graph_tail_summary.py runs/graph-tail-replay runs/graph-tail-replay/holdout.json
```

To recompute the concurrent-load results, unpack the request logs and run the summary on them.

```sh
mkdir -p runs/graph-mixed-replay
tar -xzf results/graph-mixed-load/runs.tar.gz -C runs/graph-mixed-replay
python3 scripts/graph_mixed_summary.py runs/graph-mixed-replay runs/graph-mixed-replay/summary.json
```
