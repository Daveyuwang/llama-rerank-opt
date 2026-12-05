# llama-rerank-opt

Patches for [llama.cpp](https://github.com/ggml-org/llama.cpp) that speed up `/v1/rerank` for causal (LLM-based)
rerankers such as Qwen3-Reranker, together with the benchmark scripts, figures and recorded data behind every number.

- **RTX 5080 (CUDA, patches `0001` to `0004`, N=32)**: throughput rises **+81.9%** on Qwen3-Reranker-0.6B (P95 -37.0%,
  99% top-1 agreement) and **+71.6%** on Qwen3-Reranker-4B (P95 -29.2%). On 4B, patched llama.cpp has 21% higher
  throughput than vLLM bf16 on the same workload.
  Adding the multi-key CUDA Graph cache (`0005` and `0006`) halves 0.6B single-document P95 (28.5 to 14.3 ms).
- **Apple M5 MacBook Air (Metal 4, patches `0001` and `0002`, N=32)**: throughput rises **+58.2%** on 0.6B (P95 -22.8%)
  and **+65.0%** on 4B (P95 -35.9%; +58.8% and -24.0% in Session 1) with 100% top-1 agreement, cutting SoC energy per
  document (`powermetrics`) by 37.2% (0.6B burst) and 43.0% (4B domain-balanced).

## What the patches change

A causal reranker scores each document as its own prompt, and every prompt of a request starts with the same template
and query. Stock `llama-server` evaluates that shared prefix once per document. Its CUDA flash-attention (FA) kernel
also computes K/V blocks hidden completely by the attention mask, which is most of the work in a ubatch of many short
prompts.

| Patch | Change |
| --- | --- |
| `0001-server-rerank-shared-prefix` | Evaluates the query prefix once for the documents of a request that start in the same batch: prefix tokens enter the batch once, tagged with all joined sequence ids, and each document appends its own suffix. Requires unified KV (`-kvu`). Adds server tests. |
| `0002-server-rerank-tokenize-query-once` | Tokenizes the template and query once per request instead of once per document. Applies after `0001`. |
| `0003-cuda-fa-skip-masked-kv` | Extends the FA mask scan to find, per query tile, the first visible K/V block and longest hidden run; the MMA kernel skips them through its block order while keeping the stock main loop. Adds `test-backend-ops` cases. |
| `0004-cuda-fa-whole-tiles-sm120` | Schedules whole tiles instead of stream-k on `sm_120` GPUs when K/V length is at most twice the query count. |
| `0005-cuda-graph-multi-key-cache` | Keys `ggml-cuda`'s CUDA Graph cache by topology, shapes and pointers so each batch shape keeps its own captured graph instead of resetting a single slot. Lengthens the idle sweep from 10 s to 60 s and evicts LRU uncaptured entries first under a cap (`GGML_CUDA_GRAPH_CACHE_SIZE`, default 64). Adds server tests. Applies after `0002`. |
| `0006-cuda-graph-optimize-key` | Stops `graph_optimize` from inserting a pre-allocation cache key that `graph_compute` never looks up, and removes `0005`'s default cap so only the idle sweep evicts (`GGML_CUDA_GRAPH_CACHE_SIZE` still sets a cap; report section 2.6 recommends one for generation, multi-GPU and concurrent traffic). Applies after `0005`. |
| `optional/0007-server-rerank-graph-buckets` | Pads variable-length rerank ubatches to fixed bucket sizes using a reserved scratch `seq_id`. A startup guard disables padding when the model or KV cache is not fully on a CUDA GPU with graphs enabled (report section 7 lists the cases the guard misses). Optional: helps single-document 0.6B tail latency, but costs throughput on 4B and concurrent mixed load (report section 2.7). Applies after `0006`. |

The patches apply to llama.cpp [b94959a](https://github.com/ggml-org/llama.cpp/commit/b94959a64d011915d77a5381c7d4846dcda99530).
They are not part of upstream llama.cpp; patch `0001` is proposed in [ggml-org/llama.cpp#33324](https://github.com/ggml-org/llama.cpp/issues/33324).
[docs/report.md](docs/report.md) documents the full design, ablations and limitations.

## Results

The N=32 tables below use held-out ToolRet queries with 32 candidate tools per request. Each server handles one request
at a time for two sessions of five rounds (200 requests per server and model). llama.cpp serves `Q8_0` GGUF files
with `-np 32 -kvu -b 8192 -ub 2048 -fa on`. vLLM 0.34 serves the original `bf16` checkpoints with
default automatic prefix caching (APC) on the same prompt text.

### Cross-platform throughput and latency

![RTX 5080 N=32 P95 latency, Apple M5 Metal N=32 throughput gain, and RTX 5080 N=1 CUDA Graph P95](docs/figures/cross-platform-rerank.png)

*The top panel shows RTX 5080 P95 latency at N=32. Parentheses give the throughput gain over stock. At lower left,
throughput gains on M5 Metal are paired with the P95 change in parentheses (Q8_0, patches `0001` and `0002`).
At lower right, Base uses `0001` to `0004`, Cache adds `0005` and `0006`, and Padded adds `0007`.*
[Figure script](scripts/make_figures.py)

**RTX 5080 (WSL2, CUDA, patches `0001` to `0004`, N=32):**

| Model | Metric | Stock | Patched (`0001` to `0004`) | Change vs stock (95% CI for P95) | vLLM (`bf16`, APC on) |
| --- | --- | ---: | ---: | --- | --- |
| Qwen3-Reranker-0.6B | P50 / P95 latency | 180.9 / 219.8 ms | 79.5 / 138.5 ms | P50 -56.1%, P95 -37.0% (-38.2% to -31.6%) | 39.5 / 49.6 ms |
| Qwen3-Reranker-0.6B | Throughput / Top-1 | reference | 99% same top-1 | +81.9% throughput | +264.5% over stock, 100% top-1 |
| Qwen3-Reranker-4B | P50 / P95 latency | 614.7 / 733.2 ms | 266.9 / 519.1 ms | P50 -56.6%, P95 -29.2% (-29.9% to -21.9%) | 256.7 / 625.3 ms |
| Qwen3-Reranker-4B | Throughput | reference | | +71.6% throughput | +41.7% over stock |

**Apple M5 MacBook Air (macOS 26.6.2, Metal 4, patches `0001` and `0002`, N=32):**

| Model | Stock P50 / P95 | Patched P50 / P95 | P95 change (95% CI) | Throughput change | Top-1 agreement / ΔnDCG@10 |
| --- | ---: | ---: | --- | ---: | --- |
| Qwen3-Reranker-0.6B | 1,292.0 / 1,653.3 ms | 623.6 / 1,276.6 ms | -22.8% (-25.0% to -19.5%) | +58.2% | 1.00 / 0.0000 |
| Qwen3-Reranker-4B | 10,811.0 / 15,401.8 ms | 5,716.6 / 9,878.4 ms | -35.9% (-40.0% to -25.0%) | +65.0% | 1.00 / 0.0000 |

- **Contribution by layer (RTX 5080, 0.6B)**: at N=32, server patches alone (`0001` and `0002`) raise throughput by
  +60.7% (P95 -26.8%) by evaluating 39.7% fewer prompt tokens; CUDA patches alone (`0003` and `0004`) add +20.1%
  throughput (P95 -17.5%). At N=8, all four patches raise throughput by +57.7% (P95 -38.5%), mostly from `0001` and
  `0002` (+48.4%). On M5 Metal, `0001` and `0002` cut prompt tokens per session from `898,150` to `550,964` (-38.7%)
  and raise MetaTool N=32 throughput by +230.5% (0.6B) and +239.0% (4B). In the 4B M5 run, `stock` spiked in Session 2
  rounds 0 and 1; in Session 1 alone, patched still achieved +58.8% throughput and -24.0% P95 ([report section
  4.17](docs/report.md#417-apple-silicon-m5-metal-and-cpu)).
- **Against vLLM (RTX 5080)**: vLLM's lead on 0.6B comes from cross-request prefix caching on repeated rounds. Without
  APC, vLLM takes 133 ms P50 at N=32 (slower than patched llama.cpp), and Nsight Systems traces (`results/profile/`)
  confirm that `all` (122 to 128 ms) beats vLLM (143 to 145 ms) on cold unseen N=32 `apibank` requests. On 4B, patched
  llama.cpp has 21% higher throughput than vLLM at N=32 and 7% higher at N=8. vLLM has the lower median latency at
  both sizes. The comparison includes the difference between `Q8_0` and `bf16` weights.
- **Single-document latency (`0005` to `0007`, RTX 5080)**: at N=1 nothing is shared, so `0001` to `0004` match stock
  (1,600 requests: -1.3% throughput, -3.8% P95). Adding the multi-key CUDA Graph cache (`0001` to `0006`) halves 0.6B
  N=1 P95 on repeated held-out queries (28.5 to 14.3 ms) and on prompts sent once (28.4 to 14.3 ms), while matching or
  beating four patches on 4B at every size. Optional padding (`0007`) cuts 0.6B N=1 P95 further (to 11.7 ms repeated,
  10.7 ms sent once) at about 2% lower 0.6B throughput at N=8 and N=32, and slows 4B ([report section
  4.12](docs/report.md#412-isolating-the-effect-of-rerank-padding)).
- **End-to-end tool-calling agent (RTX 5080)**: with a warm Qwen3-8B planner, switching from stock reranking to the
  five-patch build with padding enabled cut instruction-to-SQL-result P95 from 375.6 to 314.3 ms. Both builds returned
  the same tool calls and answers on all 64 paired attempts. Giving the planner all 32 tools directly had the lowest median (182.8 ms) and used 4.62 GiB less
  peak GPU memory ([docs/tool-agent.md](docs/tool-agent.md#results-on-the-rtx-5080)).

### Kernels, concurrent load and why `0007` is optional

![RTX 5080 Nsight Compute FA attribution and concurrent mixed-load P95 with and without 0007 padding](docs/figures/kernels-and-padding.png)

*The upper panel shows median FA main-kernel time and SM balance on RTX 5080. The lower panel shows pooled P95
with an uncapped graph cache, at 30 or 40 eight-document requests/s plus two 32-document requests/s.
The percentage under each group gives the P95 change from adding padding.*
[Kernel measurements](results/profile/fa_ncu_main.json) · [Mixed-load measurements](results/graph-mixed-load/summary-0006-nocap.json)

- **FA kernels and prefill**: on Qwen3-0.6B attention shapes (`test-backend-ops`, 2,048 queries), `0003` and `0004` cut
  FA kernel time by 68.7% (9 sequences), 59.5% (9 sequences after a 96-token shared prefix) and 26.3% (one 2,048-token
  causal sequence, where `0004` raises SM balance from 62.1% to 78.8%). Long single sequences pay 0.4% to 0.9%.
  Single-sequence prefill (`llama-bench`, `-ub 2048`) speeds up +4.8% to +7.6% for 1k to 4k prompts and slows 0.3% at
  32k.
- **Open-loop and mixed arrivals**: under Poisson N=32 arrivals, stock saturates near 7.6 req/s while `0001` to `0004`
  complete all 12 req/s at 0.95 s P95. Under mixed arrivals (2 N=32/s plus 40 N=8/s), N=32 P95 drops from 31.8 s to
  1.36 s.
- **Concurrent padding tradeoff**: at all four concurrent load points (49,335 completed requests, zero failures),
  `0001` to `0006` without a cache cap beats four patches (P95 5% to 14% lower), whereas adding `0007` raises pooled
  P95 at every point by 4% to 63% ([report section 4.13](docs/report.md#413-cuda-graph-padding-under-concurrent-mixed-load)).

### Quantization, power, memory and Apple Silicon thermals

![Cross-platform 0.6B quantization accuracy and Apple M5 300 s sustained fanless thermal power and throughput](docs/figures/edge-quant-thermal.png)

*The upper panel shows rank correlation against CUDA F16 over 20 held-out queries at N=32. Flip counts mark changes in
top-1 with a reference margin of at least 0.5 logit. The lower plots show M5 SoC power and throughput in 10 s bins.
The bands near 60 and 100 s mark the first bin with Heavy thermal pressure for each build. The bottom labels give throughput
and energy per document in the final minute.*

- **Quantization and memory**: `Q8_0` weights preserved the F16 top-1 result for all 20 queries at N=32 on CUDA,
  Metal and CPU. At N=8, CUDA and CPU each changed one near-tie. A `q8_0` KV cache keeps top-1
  ranking on both hosts while cutting RTX 5080 GPU memory by 1,590 MiB (at +10% to +23% N=32 P95) and Apple M5 peak
  physical footprint by 43.2% on 0.6B (3.7 to 2.1 GiB) and 44.7% on 4B `Q4_K_M` (4.7 to 2.6 GiB). On both CUDA and
  Metal, `Q4_K_M` and `IQ4_XS` built with the dev importance matrix flip `apibank_query_64` decisively while a
  no-imatrix 0.6B `Q4_K_M` does not; 4-bit weights save memory, not time. A `q4_0` KV cache breaks ranking
  ([report section 4.15](docs/report.md#415-weight-and-kv-cache-quantization), [docs/edge.md](docs/edge.md)).
- **Energy and sustained thermals**: on RTX 5080 (`nvidia-smi` board power, 25 s windows), `graph6` cuts energy per
  document by 44% on 0.6B (1,048 to 584 mJ/doc) and 39% on 4B (4,991 to 3,030 mJ/doc) ([report section
  4.16](docs/report.md#416-power-energy-and-memory)). On Apple M5 (`powermetrics` SoC power, not wall power), `0001`
  and `0002` cut energy per document by 37.2% in a 25 s 0.6B burst (517.1 to 324.9 mJ/doc), 45.8% in a 120 s 4B window
  (43.0% balanced 50/50 by domain), and 30.4% over a 300 s sustained fanless run (403.5 to 280.7 mJ/doc; 32.7% lower
  energy and +59.3% throughput in the thermally settled final minute). CPU-only 0.6B draws 0.00 W GPU and costs
  2,520.3 mJ/doc, 7.8x Metal patched ([report section 4.17](docs/report.md#417-apple-silicon-m5-metal-and-cpu)).
- **Correctness**: all 4,464 `FLASH_ATTN_EXT` cases pass against the CPU reference on RTX 5080, including both
  1,024-query multi-word bitmap cases. All 12 rerank server tests pass on RTX 5080 CUDA (`split6`), Apple M5 Metal and
  Apple M5 CPU (14/14 with CUDA Graph tests on RTX 5080), and stock fails the expected 6 sharing tests on both GPUs.
  Top-1 differs from stock in 2 of 200 N=32 CUDA requests (one near-zero-score query) and 0 of 200 on Metal
  ([report section 6](docs/report.md#6-correctness)).

## When it helps

In a standalone test of `0001` on llama.cpp `4663f9c`, stock and patched servers both completed 344/344 scheduled
requests at 32,768 KV tokens. At 1,024 KV tokens, stock completed 288/344 while `0001` completed all 344/344
([per-request outcomes and CPU replay](results/prefix-capacity/README.md)).

- Prefix sharing requires a unified KV cache (`-kvu`). `llama-server` defaults to split KV whenever `-np` is set, which
  makes stock about 2.5x slower at N=32; the patches leave split KV unchanged.
- Documents share the prefix when they enter the same batch as the end of the prefix and their suffix fits in that
  batch. More slots and larger ubatches increase sharing: `-np 32 -kvu -ub 512` raises throughput by +34.2% at N=32 and
  +33.9% at N=8; server defaults (4 slots, `-ub 512`) raise it by +20.1% and +21.4%.
- Sharing is off for recurrent or hybrid models, sliding-window KV caches (without `--swa-full`), draft models,
  mean-pooled classifiers, media requests and requests with an activated LoRA.
- `0003` skips masked K/V blocks for GQA models on Ampere or newer NVIDIA GPUs in ubatches of at least 256 queries
  (with `-kvu`; 1,024 otherwise); `0004` applies to `sm_120` GPUs only.
- CUDA patches (`0003` to `0007`) were measured on one RTX 5080 under WSL2; server patches (`0001` and `0002`),
  quantization accuracy and SoC power were also measured on an Apple M5 MacBook Air.

## Try it

Works on Linux or WSL2 (NVIDIA CUDA) and macOS (Apple Silicon Metal or CPU). You need CMake, git, curl, Python 3
(standard library only for benchmarks) and `hf` from `huggingface_hub` to download models. From this repository:

```sh
git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout b94959a64d011915d77a5381c7d4846dcda99530
cp -R llama.cpp llama.cpp-stock
scripts/apply_patches.sh llama.cpp     # patches 0001 to 0006; patches/optional/ holds 0007
scripts/build.sh llama.cpp             # defaults to metal on macOS, cuda on Linux
scripts/build.sh llama.cpp-stock
```

On CUDA, `build.sh` targets RTX 50 (`sm_120a`); set `CUDA_ARCH` for other GPUs (such as `CUDA_ARCH=89` for RTX 40) and
pass extra CMake flags in `CMAKE_ARGS`. Use `CMAKE_ARGS=-DBUILD_SHARED_LIBS=OFF` if CUDA or OpenSSL live outside the
system library path, and `-DLLAMA_USE_PREBUILT_UI=OFF` to skip downloading the web UI. For macOS CPU-only builds and
`powermetrics` steps, see [docs/edge.md](docs/edge.md#apple-silicon).

Download the model and build the ToolRet workload:

```sh
hf download ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF qwen3-reranker-0.6b-q8_0.gguf \
    --revision a02f48bb4f057028298c21fa033da2b30d7742d5 --local-dir models
python3 scripts/rerank_bench.py prepare --out data/cases.jsonl
```

`prepare` reads ToolRet from the Hugging Face datasets server. Every recorded run row carries the LF-normalized SHA-256
`89ef79e89aab13efa35c5c2922dd758a1d78d7cd596221b169aa71c7bbb6fd33`; a different hash means ToolRet has changed. The
settings and manifests of the quantization, edge, power and Apple Silicon runs hash the file as stored with CRLF line
endings (`e62506c0cab9abd6d099ba6379b45b27cb354a8be131a4863c0355f609397020`); `tr -d '\r' < data/cases.jsonl | sha256sum`
matches the LF hash.

Serve with the patched build:

```sh
llama.cpp/build/bin/llama-server -m models/qwen3-reranker-0.6b-q8_0.gguf --reranking -fa on -ngl 99 \
    -np 32 -kvu -b 8192 -ub 2048 -c 32768
```

Run a quick held-out A/B (about 20 seconds on RTX 5080, 1 minute on Apple M5):

```sh
export MODEL=models/qwen3-reranker-0.6b-q8_0.gguf
SESSIONS=1 ROUNDS=1 scripts/ab_holdout.sh runs/quick \
    stock=llama.cpp-stock/build/bin/llama-server patched=llama.cpp/build/bin/llama-server
```

Without `SESSIONS` and `ROUNDS`, `ab_holdout.sh` runs the full protocol (2 rotated sessions of 5 rounds). To include
vLLM, download a Hugging Face checkpoint (such as `Qwen/Qwen3-Reranker-0.6B`) and append `vllm=vllm:PATH_TO_CHECKPOINT`
(`VLLM` sets the command name).

### Reproduce the tables and figures on CPU

The first command recomputes the 0.6B stock and four-patch results from recorded requests. The second uses `uv` to
install the plotting dependencies and regenerate all three figures.

```sh
python3 scripts/ab_compare.py results/ab-holdout/runs/stock.jsonl results/ab-holdout/runs/all.jsonl
uv run scripts/make_figures.py
```

### Replay the tool-agent results on CPU

This command checks both tool-agent summaries against the archived requests and GPU memory samples. A successful
replay ends with `Both summaries match.`

```sh
(
    set -eu
    mkdir -p runs
    replay=$(mktemp -d runs/tool-agent-replay.XXXXXX)
    for cache in cache-on cache-off; do
        echo "$cache"
        mkdir "$replay/$cache"
        tar -xzf "results/tool-agent/$cache.tar.gz" -C "$replay/$cache"
        python3 -B scripts/tool_agent_summary.py "$replay/$cache" --json "$replay/$cache.json"
        diff -u "results/tool-agent/$cache.json" "$replay/$cache.json"
    done
    echo 'Both summaries match.'
)
```

## Reproducing the other measurements

`ab_holdout.sh`, `openloop.sh` and `mixed_load.sh` read `MODEL` and take servers as `NAME=PATH`, using the first server
as the reference. The remaining scripts read server binaries from environment variables or positional arguments; see
each script header or linked guide.

| Script | Measures | Recorded output |
| --- | --- | --- |
| `scripts/ab_holdout.sh` | held-out A/B; `SERVER_ARGS` changes flags, `vllm:DIR` adds vLLM, `WARMUP_PARTITION=dev BENCH_ARGS=--each-candidate` sends each prompt once | `results/ab-holdout/`, `results/configs/`, `results/model-4b/`, `results/cuda-graph/`, `results/cuda-graph-4b/`, `results/padding-holdout/`, `results/patch-split/`, `results/apple-silicon/` |
| `scripts/openloop.sh` | Poisson arrivals of N=32 requests at fixed rates | `results/openloop/` |
| `scripts/mixed_load.sh` | concurrent N=8 and N=32 arrivals | `results/mixed/` |
| `scripts/fa_kernel_ab.sh` | FA kernel time with `test-backend-ops`, rotated build order | `results/kernel/` |
| `scripts/prefill_bench.sh` | single-sequence prefill with `llama-bench`, rotated build order | `results/prefill/` |
| `scripts/nsys_rerank.sh`, `scripts/nsys_analyze.py` | Nsight Systems 0.6B timeline attribution for llama.cpp and vLLM | `results/profile/` |
| `scripts/ncu_fa.sh` | FA per-kernel breakdown (`MODE=nsys`) and Nsight Compute counters (`MODE=ncu`) | `results/profile/` |
| `scripts/graph_tail_ab.sh`, `scripts/graph_tail_summary.py` | padding off/on isolation on dev and holdout | `results/graph-tail/` |
| `scripts/graph_mixed_ab.sh`, `scripts/graph_mixed_summary.py` | padding off/on under concurrent N=8 and N=32 load | `results/graph-mixed-load/` |
| `scripts/padding_kernel_choices.py` | FA and matmul kernel choices changed by padding, from a padded debug log (report section 2.7) | `results/graph-key/` |
| `scripts/tool_agent_ab.sh`, `scripts/tool_agent_summary.py` | end-to-end tool selection with Qwen3-8B planner and 0.6B reranker ([reproduce](docs/tool-agent.md#reproduce)) | `results/tool-agent/` |
| `scripts/prefix_capacity_ab.sh`, `scripts/prefix_capacity_summary.py` | standalone `0001` under KV cache pressure on `4663f9c` ([reproduce](results/prefix-capacity/README.md#repeat-on-a-gpu)) | `results/prefix-capacity/` |
| `scripts/quant_matrix.sh`, `scripts/make_calibration.py`, `scripts/quant_compare.py`, `scripts/pool_runs.py` | quantized weights and KV caches: model creation, accuracy against F16, latency ([guide](docs/edge.md#quantization-matrix)) | `results/quant/` |
| `scripts/edge_regression.sh`, `scripts/edge_summary.py` | one-command accuracy and latency regression against a reference ([guide](docs/edge.md#one-command-regression)) | `results/edge/`, `results/apple-silicon/` |
| `scripts/power_window.sh`, `scripts/power_summary.py` | power (`nvidia-smi` or `powermetrics`), energy per document, memory and 300 s thermal runs ([guide](docs/edge.md#power-energy-and-memory)) | `results/power/`, `results/apple-silicon/` |
| `scripts/server_tests.sh` | rerank server tests (by default the slow ones) against one build with binary and test file hashes | `results/tests/` |
| `scripts/make_figures.py` | generates the three summary figures from JSON in `results/` | `docs/figures/` |

Run the CUDA FA correctness suite with `llama.cpp/build/bin/test-backend-ops test -o FLASH_ATTN_EXT -b CUDA0`. For the
kernel A/B, apply only the new test cases to stock first:
`git -C llama.cpp-stock apply --include='tests/*' "$PWD/patches/0003-cuda-fa-skip-masked-kv.patch"`. The server tests of
`0001`, `0002` and `0005` to `0007` live in `tools/server/tests/unit/test_rerank.py` (marked `slow`); run them with
`scripts/server_tests.sh NAME SERVER 'shared_prefix or tokenize_query_once or graph'` (or omit the third argument for
`0001` and `0002` only). `MARK=` with an empty third argument runs the whole file, whose other tests load
jina-reranker-v1-tiny-en from `JINA_MODEL`.

## Layout

| Path | Content |
| --- | --- |
| `patches/` | six core patches in application order; `patches/optional/` holds rerank padding (`0007`) |
| [upstream/](upstream/) | standalone patch `0001` for llama.cpp `4663f9c` |
| `scripts/` | patch, build, workload, benchmark, profiling, analysis and figure scripts |
| `results/` | recorded measurements, indexed in [results/README.md](results/README.md) |
| `docs/figures/` | summary figures generated by `scripts/make_figures.py` |
| [docs/report.md](docs/report.md) | full design, method, results and limitations |
| [docs/tool-agent.md](docs/tool-agent.md) | end-to-end tool selection, planner cache settings and CPU replay |
| [docs/edge.md](docs/edge.md) | edge regression, quantization matrix, power and memory, Apple Silicon steps |

## License

MIT, see [LICENSE](LICENSE). The patches modify llama.cpp, which is MIT licensed by the ggml authors.
