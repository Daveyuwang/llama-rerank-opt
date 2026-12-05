# Recorded results

The patched benchmarks ran on llama.cpp b94959a. The standalone prefix-capacity comparison used 4663f9c. All CUDA runs
used an RTX 5080 under WSL2; `apple-silicon/` and `tests/server-tests-m5-*.txt` ran on an Apple M5 MacBook Air
(24 GB unified memory, macOS 26.6.2, Metal 4). Server names: `stock` is the base; `all` is patches 0001 to 0004; `server` is 0001 and 0002; `cuda`
is 0003 and 0004; `wt` is 0004 alone; `vllm` is vLLM 0.34.0 with its default prefix caching and `vllm-noapc` without it.
For the kernel A/B, `stock` carries the test part of 0003. The kernel and prefill results were measured with an earlier
version of 0001, which neither `test-backend-ops` nor `llama-bench` runs. The section numbers refer to `docs/report.md`.

The CUDA Graph builds `graph` to `graph7` come from the patch series before December 1, in which one patch 0005 held the
multi-key cache and the padding, now 0005 and the optional 0007. `graph` is the four patches plus that 0005 (five
patches); `graph5` adds a first version of the startup guard; `graph6` is 0001 to 0006 before the final revision of the
startup guard and of the 0006 cache cap; `graph7` has the C and C++ sources of the published 0001 to 0007 apart from a
comment in 0005 and the output flag of the pad tokens in 0007, with the server tests from before the split. All four
switch the padding with `LLAMA_RERANK_GRAPH_BUCKETS`, and `graph7` with padding off stands for 0001 to 0006. `split5`,
`split6` and `split7` are builds of the published 0001 to 0005, 0001 to 0006 and 0001 to 0007, and `cpu-split7` a
CPU-only build of 0001 to 0007. Result files named after 0005 or 0006 (`dev-0006.*`, `summary-0006*`) use the patch
numbers of their time.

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
| `profile/` | Nsight Systems timeline summaries (`*.nsys.{txt,json}`; the vLLM records use `--gap-ms 12 --min-kernels 20` with `--skip 12` for APC off and `--skip 13` for APC on, and reproduce the phase medians in `vllm_nsys_summary.txt`), matched no-profiler client timings (`noprof_*.client.jsonl`), Phase 2 bucketed replay trace (`nsys_llama_p2_buckets.*`), FA timing by kernel during graph replay (`fa_nsys_breakdown.txt` and per-launch samples in `fa_nsys_launches.tsv.gz`), and Nsight Compute FA hardware-counter summary and raw CSVs (`fa_ncu_summary.txt`, main-kernel medians in [fa_ncu_main.json](profile/fa_ncu_main.json), raw captures in `fa_ncu_csvs.tar.gz`) for `stock`, `0003` alone and `all` (0003 + 0004) | 4.10 |
| `cuda-graph/` | held-out A/B of `all` (0001 to 0004) vs `graph` (five patches) (`ab-all-graph.json`, `all.jsonl`, `graph.jsonl`, `log.txt`) and cross-checks against recorded `stock` and `vllm` (`ab-stock-graph.json`, `ab-graph-vllm.json`, `cross-compare.txt`) | 4.11 |
| [graph-tail/](graph-tail/) | Six three-way development sessions and four holdout sessions. Each archive includes raw requests, server logs, summaries and launch settings. Each JSON report includes per-session APIBank N=8 tails and query-bootstrap comparisons. `dev-0006.*` repeats the development sessions with `graph6` in place of `graph`, padding off and on (cache cap 64), `dev-0006-nocap.*` with `graph7` and no cap, and `dev-4b-0006.*` runs them with Qwen3-Reranker-4B and `graph7`, no cap. | 4.4, 4.12 |
| [graph-mixed-load/](graph-mixed-load/) | Concurrent 8- and 32-document requests with four patches, five patches with padding off, and five with padding on. The archive contains scheduled arrivals, dispatch and completion times, response errors, server logs and launch settings. `summary-0006.json` and `runs-0006.tar.gz` repeat the three sessions with `graph6` (cache cap 64), `*-0006-nocap*` with `graph7` and no cap. | 4.13 |
| [padding-holdout/](padding-holdout/) | held-out A/B of `all`, `graph7` with padding off (`graph7-nopad-wrapper.txt`, `LLAMA_RERANK_GRAPH_BUCKETS=0`) and `graph7` with padding on, 3 rotated sessions, for the 0.6B (`06-*`) and 4B (`4b-*`) models: `ab_compare.py` summaries against `all` and of off against on, console output, raw runs and server logs in `runs.tar.gz` | 4.4, 4.12 |
| [patch-split/](patch-split/) | runs after the split of the old 0005: a held-out A/B of `all`, `split6` and `graph7` with padding off (`p6` and `nopad` in the file names and archives, `graph7-nopad` in `servers.txt`; `holdout-*`, 3 sessions) and its repeat with `graph7` without padding against `split6` alone (`holdout2-*`, 4 sessions); N=1 requests that send every candidate once (`rerank_bench.py --each-candidate`, dev warm-up, 3 sessions) with `all`, `split6` and `split7` (`p7`) for the 0.6B (`cold-06-*`) and 4B (`cold-4b-*`) models. `ab_compare.py` summaries, console output, the wrappers and binaries of `split5` to `cpu-split7` and the `graph7-nopad` wrapper, whose `runs` line hashes the `graph7` wrapper (`servers.txt`; the binaries of `all` and `graph7` are in the table below), raw runs and server logs in `runs.tar.gz` | 2.7, 4.4, 4.12 |
| [cuda-graph-4b/](cuda-graph-4b/) | held-out A/B of `all` against `graph6` with Qwen3-Reranker-4B (`ab-all-graph6.json`, console output in `ab-all-graph6.txt`, raw runs and server logs in `runs.tar.gz`) | 4.4 |
| [quant/](quant/) | quantized models (`models/`: manifests with commands and SHA256, quantize logs; `*-control2.*` is the Q4_K_M without importance matrix and with the q8_0 rank head), the weight and KV cache matrix of stock and `graph6` pooled over two passes (`matrix/`: `acc-SERVER-REF-CONFIG.json` accuracy against the reference, `CONFIG/ab-stock-patched.json` latency, `c1/stock.jsonl` the F16 reference run for other platforms, both passes in `runs.tar.gz`), and Nsight Systems kernel tables with F16 and q8_0 KV (`nsys/`) | 4.15 |
| [edge/](edge/) | `edge_regression.sh` runs of local and ggml-org models (`summary.md`, `summary.json`, accuracy and latency comparisons, settings; raw runs in `runs.tar.gz`). `edge-ctl` adds the Q4_K_M without importance matrix and with the q8_0 rank head (`q4kmctl8`), and compares the imatrix model with it directly (`acc-q4kmctl8-q4km.*`). [acc-f16-q4kmctl8.json](edge/edge-ctl/acc-f16-q4kmctl8.json) compares the no-imatrix control against stock CUDA F16 for the quantization figure. `edge-06` also runs the local Q8_0 model on `graph6` with padding on (`locq8g6`); every other server in `edge-06`, `edge-4b` and `edge-ctl` is `stock`. | 4.15 |
| [power/](power/) | one `power_window.sh` window per configuration: `power.json` (power, energy, latency, memory), the sample counts, settings and resident memory; samples, requests and server logs in `runs.tar.gz`. The `g6-*` windows run `graph6` with padding on, the `stock-*` windows `stock`. | 4.16 |
| [apple-silicon/](apple-silicon/) | Apple M5 Metal and CPU runs using the RTX 5080 GGUF files: rotated held-out A/B (`ab-06/`, `ab-4b/`), cross-platform accuracy regressions (`edge-06/` against RTX 5080 F16, `edge-4b/` against `metal-stock-4b-q8`, plus isolated `q8_0` KV comparisons), `powermetrics` power and unified-memory windows (`power/`, 8 configurations), and 300 s sustained thermal windows (`thermal/`, `stock-06` and `patch-06`). Summaries and settings are uncompressed; raw requests, `powermetrics` captures and trimmed server logs are in each subdirectory's `runs.tar.gz`. | 4.17 |
| [tool-agent/](tool-agent/) | Direct tool calling, stock reranking and five-patch reranking on the same 16 tasks. Each cache setting has a summary and an archive with per-attempt calls and answers, GPU memory samples, server logs and settings. | [Agent results](../docs/tool-agent.md#results-on-the-rtx-5080) |
| [graph-key/](graph-key/) | Cache keys, captures and evictions of `graph5` (the recorded `graph_optimize` lookup, llama-server sha256 6ee3af9a...) and `graph6` (615f5629...) on the dev rounds (`cache-keys.txt`), a four-session dev A/B of the recorded five-patch binary (9873205c...) against `graph6` with padding off and on (`padding-off.json`, `padding-on.json`, `table.txt`; raw requests, server logs and settings in `runs.tar.gz`), and the key counts of `graph7` without a cache cap on held-out rounds of both model sizes and on the dev rounds without padding (`cache-keys-final.txt`; requests and the graph lines of the server logs in `keys-final.tar.gz`). `scripts/graph_cache_keys.py` counts the keys in the server logs | 2.6, 6 |
| `tests/` | summary lines of the FA tests and the server tests: the pytest command, the hashes of the server binary and of `test_rerank.py`, and pytest's result lines. `server-tests-graph.txt` is the recorded five-patch build with the tests of 0001 and 0002; `server-tests-0005.txt`, `server-tests-0006.txt` and `server-tests-0007.txt` are `split5`, `split6` and `split7` with all tests of their patches, `server-tests-0007-cpu.txt` is `cpu-split7`, `server-tests-m5-metal.txt` and `server-tests-m5-cpu.txt` are the Apple M5 Metal and CPU builds (0001 to 0006) with the 12 tests of 0001 and 0002, `server-tests-m5-metal-stock.txt` is the stock M5 Metal build with the same tests, `server-tests-upstream-0001-4663f9c-m5.txt` and `server-tests-upstream-stock-4663f9c-m5.txt` are `upstream/0001` on `4663f9c` and stock `4663f9c` (M5 Metal) with the test file of `upstream/0001`, whose `test-server-component` output is `test-server-component-upstream-0001-4663f9c-m5.txt` (stock: 57 tests, 257 assertions, 0 failures), the files with `0c8a972` are the same on llama.cpp master `0c8a972` on the RTX 5080 (`rtx5080`) and, for `upstream/0001`, in a CPU build with AddressSanitizer and UndefinedBehaviorSanitizer (`asan-ubsan`), except that pytest runs the whole test file (the 9 tests of `upstream/0001` and upstream's 18 others, which load jina-reranker-v1-tiny-en: `ggml-model-f16.gguf` of `ggml-org-dev/jina-reranker-v1-tiny-en-GGUF`, sha256 `ad9f450c...`), and the negative controls are the four-patch build with the tests of 0005 to 0007 (`server-tests-0004-negative.txt`) and `split5` with the test of 0006 (`server-tests-0005-negative.txt`). `score-batching.txt` has the score changes that batching causes in stock and with the patches. The earlier CUDA stock run (`server-tests-stock.txt`) predates the token-count assertions in the concurrent and prompt-cache tests. | 6 |
| [RTX 5080 correctness](tests/test-backend-ops-fa-rtx5080.txt) | Full FA run ([log](tests/test-backend-ops-fa-rtx5080.log.gz)) and masked-block scan launches for the two multi-word bitmap cases. The [measured split6 server](tests/server-tests-rtx5080-split6.txt) and [stock control](tests/server-tests-rtx5080-stock.txt) ran the same 12 tests as the M5 builds (test file SHA256 starts with `734164bc`). The [rebuilt six-patch server](tests/server-tests-rtx5080-rebuilt.txt) also ran the two CUDA Graph tests. | 6 |
| [prefix-capacity/](prefix-capacity/README.md) | Stock and standalone patch 0001 at three shared KV sizes, with a matched outcome for each scheduled request | [Per-request results and replay](prefix-capacity/README.md) |

The settings files of `quant/`, `edge/edge-06`, `edge/edge-4b`, `power/`, `cuda-graph-4b/` (whose console output in
`ab-all-graph6.txt` is its record), `graph-tail/dev-0006.*` and `graph-mixed-load/{summary-0006.json,runs-0006.tar.gz}`
predate the `server_sha256` helper and hash the wrapper scripts that set the library path, not the binaries they run;
the later runs (`edge/edge-ctl`, `graph-tail/dev-0006-nocap.*`, `graph-tail/dev-4b-0006.*`,
`graph-mixed-load/*-0006-nocap*`) also record the binary behind each wrapper. `server_sha256` now also records a
digest of the shared libraries next to the binary, which hold ggml, its CUDA backend and llama in a shared build; no
settings file here has that line; of the records in `tests/`, only the three `server-tests-m5-*.txt` files carry the
same digest. `padding-holdout/` has no settings file,
since `ab_holdout.sh` writes none; its servers are `all`, `graph7` and the wrapper in `graph7-nopad-wrapper.txt`. The
wrappers and their binaries, unchanged during all these runs:

| Server | Wrapper sha256 | llama-server sha256 | Version line |
| --- | --- | --- | --- |
| `stock` | 6080ba29045c5315... | 5e13ea124d322d5ff724e248e692af37179936b446a57171b4d0c268c6887681 | build 1, commit b94959a |
| `all` | e69a01a949ce404b... | 16db9555843b7598bd8804d6b6095c03773e2e7c81df73636d292845befb7765 | build 1, commit b94959a |
| `graph6` | 3d5007204217dc7f... | 615f56292317e2c8f60edb4e1ff47d89f0a43534bb8eb55db44b7537d9b4ab90 | build 2, commit a4f5d3a |
| `graph7` | 48974f3a52de71ba... | 28099c6562fc7e710129be5ed3b30fa112369a0be34c6aa3e7aeed8448bb9eef | build 6, commit d4b40e7 |
| `split5` | a60b0093f273d94b... | ac452e4ec4dac38ac9541ba1b87b50a9c4089d6fac2bf4f06628c8e742b3f194 | build 4, commit 887b09a |
| `split6` | 766ab727bf39ebb9... | 810d15217e28cab7be8e9e79ee3f98f46833dad73aeb4584522cf2e044a05c1f | build 5, commit b3a8315 |
| `split7` | 37d72a026429f68a... | d02b3190790826e32c5deb98f6d10b32358727179c4239b3ff1c6df31c1a05bc | build 6, commit f2fae84 |
| `cpu-split7` | b2c93536b8349bf1... | d7eaf07edbd5f8afa4313c8571752cfbd75c443144362ba46634ab805c990bae | build 6, commit f2fae84 |

`graph-tail/dev-4b-0006.tar.gz` ran between two versions of `server_sha256`: its `settings.txt` lists the binary
behind each wrapper as a plain sha256sum line instead of an indented `runs` line. In `quant/models/`, the
`-noimatrix` model of the 0.6B manifest came from the first `CONTROL=1` path, which kept the default q4_K rank head;
`quant_matrix.sh` now names the control `-noimatrix-q8head` and gives it the q8_0 head, as in the `control2` manifest.
The counts of `graph-key/cache-keys.txt` came from a predecessor of `scripts/graph_cache_keys.py` with the same
counters; their debug logs were not kept, so only `cache-keys-final.txt` can be recomputed from this repository.

The archives of `quant/`, `edge/`, `power/`, `apple-silicon/`, `cuda-graph-4b/`, `padding-holdout/`, `patch-split/` and the `*-0006*`
archives keep the server logs without their per-slot `select`, `launch_slot_` and `release` lines;
`graph-key/keys-final.tar.gz` keeps only the CUDA graph, padding and startup lines of its debug logs.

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
