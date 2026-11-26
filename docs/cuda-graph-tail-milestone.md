# Decide when rerank requests should use CUDA Graph padding

Choose a default for patch `0005` on Qwen3-Reranker-0.6B Q8_0 on the RTX 5080. The goal is to retain its single-document P95 gain and determine whether padding makes the slowest eight-document APIBank requests more expensive. Budget one engineering day for measurement and a second if the result points to a code change.

**Completed on November 25, 2026.** Keep the existing padding default on this configuration. It lowered APIBank N=8 P95 in all six same-binary dev comparisons. The four holdout sessions met both prespecified latency targets. [Milestone results](report.md#412-isolating-the-effect-of-rerank-padding)

## Starting evidence

Both builds served the same 100 APIBank requests at N=8, ten queries measured ten times each. P95 is the nearest-rank HTTP latency. [Four-patch requests](../results/cuda-graph/all.jsonl) · [Five-patch requests](../results/cuda-graph/graph.jsonl)

| Build | Session 1 P95 | Session 2 P95 | Pooled P95 | Requests over 100 ms |
| --- | ---: | ---: | ---: | ---: |
| Patches 0001 to 0004 | 68.4 ms | 65.4 ms | 65.4 ms | 4/100 |
| Same build plus 0005 | 96.9 ms | 112.9 ms | 109.9 ms | 6/100 |

The pooled P95 change was +68%, with a 95% query-bootstrap interval from −64% to +240%. Both sessions warrant a closer look. The existing comparison changed the graph cache and padding together. For N=1 over both domains, the same comparison reduced P95 from 29.0 to 11.3 ms. [Paired comparison](../results/cuda-graph/ab-all-graph.json)

## 1. Isolate the padding cost

Run three configurations on the development partition. Use the original shuffled mix of N=1, 8 and 32 first. An N=8-only run changes which graphs are warm when a request arrives.

| Run | Server | Interpretation |
| --- | --- | --- |
| A | Four-patch binary | Contemporary performance baseline |
| B | Five-patch binary, `LLAMA_RERANK_GRAPH_BUCKETS=0` | New graph cache and reserved scratch sequence, padding disabled |
| C | Same binary as B, `LLAMA_RERANK_GRAPH_BUCKETS=1` | C versus B isolates the effect of enabling padding, including its effect on replay |

Keep CUDA Graphs enabled, use the default five-patch cache size of 64, and use the recorded 32-slot unified-KV server settings. Use one GPU with one server at a time, identical cases and no profiler. Restart the server for each run because it reads the padding flag once. [Patch implementation](../patches/0005-cuda-graph-rerank-buckets.patch) · [Server settings](../scripts/server.sh)

Use six sessions, one for each order (ABC, CBA, BCA, ACB, CAB, BAC). Each run gets one discarded warm-up round and ten measured rounds. This gives 600 APIBank N=8 measurements per configuration from ten distinct dev queries. Export `MODEL`, `CASES`, `FOUR_PATCH_SERVER` and `FIVE_PATCH_SERVER`. Give each phase a fresh directory on the persistent WSL filesystem so its raw requests and server logs survive the WSL session.

```sh
mkdir -p "$HOME/rerank-runs"
bash scripts/graph_tail_ab.sh dev "$HOME/rerank-runs/graph-tail-dev"
python3 scripts/graph_tail_summary.py "$HOME/rerank-runs/graph-tail-dev" "$HOME/rerank-runs/graph-tail-dev.json"
```

Save raw requests, server logs, binary revisions and launch settings. Compare B to C, A to B, and A to C by matching query, candidate count, session and round. Report pooled and per-session APIBank N=8 P95, counts above 100 ms, and the paired query-bootstrap interval. Use N=1 P95 over both domains to track the gain. [Pooling script](../scripts/pool_runs.py) · [Comparison script](../scripts/ab_compare.py)

## 2. Trace the difference that reproduces

Prioritize a dev P95 increase above 10% that appears in both run orders and in at least four of the six sessions. This rule picks a case to trace. The holdout decides whether the candidate meets the latency target.

- **C is slower than B.** Replay the same dev request sequence under Nsight Systems with padding off and on. Mark request and decode boundaries with IDs so a stall inside a request stays attached to it. Compare slow and typical executions of the same query. Record real and padded token counts per decode, graph capture or replay, GPU active time, and idle gaps. Extra GPU work supports a narrower padding rule. A capture on the slow path calls for checking graph reuse.
- **B and C both slow down against A.** Trace A and B first. B still reserves a scratch sequence. Check the effective sequence capacity and graph behavior before attributing the difference to the cache.
- **The timing difference is unclear.** Run two additional dev sessions with `SIZES=8`, one in BC order and one in CB order. A difference confined to the mixed schedule points to preceding requests as a variable. If neither schedule gives a repeatable effect, record the uncertainty and take the existing default into confirmation. If the original A/B/C measurements already meet both latency targets, proceed directly to confirmation.

Use profiler-off HTTP timings for decisions. The existing trace driver exercises N=1 and N=32. For N=8, replay the benchmark schedule and align the trace to explicit request markers. [Trace driver](../scripts/nsys_rerank.sh) · [Trace analyzer](../scripts/nsys_analyze.py)

## 3. Confirm the default and close the milestone

Freeze one candidate rule on dev. Compare it with A on the existing holdout in four fresh sessions, alternating which runs first, ten measured rounds per run. Include the current five-patch default as a reference if the candidate changes it. Choose the acceptance criteria before inspecting the new runs.

- For APIBank N=8, the upper end of the 95% interval for the candidate's P95 increase over A is at most 10%. For N=1 overall, the candidate's pooled P95 is at least 30% lower than A's. These are engineering targets for this milestone.
- Confirm all requests complete with valid scores for every document. Report top-1 agreement and nDCG@10 at N=8 and N=32. Investigate any new ranking discrepancy against the original five-patch results and repeat-run score variation. Run the rerank server tests if the patch changes.
- Add one table to the project report with P50, P95 and throughput by domain and N, links to the raw runs, and the decision on the default. Adopt a revised rule when it meets the latency and correctness criteria. If a candidate misses a target or the interval leaves it unresolved, record which workloads support enabling padding and keep the switch available for the others.
