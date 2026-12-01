# Faster `/v1/rerank` in llama.cpp for causal rerankers: design and measurements

This report covers the five patches in `patches/`, made against llama.cpp
[b94959a](https://github.com/ggml-org/llama.cpp/commit/b94959a64d011915d77a5381c7d4846dcda99530). Sections 4.1 to 4.9
measure the first four patches (`0001` to `0004`); sections 4.10 and 4.11 add Nsight Systems profiling and the
shape-bucketed CUDA Graph patch (`0005`). All measurements below ran on that base with these patches.

## 1. Background

llama-server scores a rerank request with a causal reranker such as Qwen3-Reranker by building one prompt per
document from the model's rerank template (instruction, query, document, closing text), evaluating each prompt as its
own sequence, and reading the score from the last token (RANK pooling). All prompts of a request start with the same
template text and query. On the ToolRet workload below this shared prefix has a median of 83 tokens (apibank) and
92 tokens (metatool), 73 of them template text.

With `-np 32 -kvu`, the 32 prompts of a request occupy 32 slots in one unified KV cache, and the server packs their
tokens into ubatches of up to `-ub` tokens. One ubatch therefore holds parts of many sequences, and the attention
mask is block diagonal: each token sees only its own sequence. This costs time in two places:

- The shared prefix is evaluated once per document, 32 times per request. 0001 evaluates it once for the documents
  that start together, which removes 39.7% of the prompt tokens of the N=32 requests in this workload (section 4.1).
- The CUDA flash-attention (FA) kernel computes K/V blocks that the mask hides entirely, namely the blocks of the
  other sequences in the ubatch. Stock trims only the masked columns at the end of each query tile (`KV_max`). A
  profile of stock on the development base e4b620a showed 34.2 ms of FA kernel time per N=32 request, while the
  visible blocks alone need about 2 ms.

## 2. Changes

| Patch | Files | Code lines | Test lines | Applies after |
| --- | --- | --- | --- | --- |
| 0001 share the query prefix in a request | `tools/server/server-context.*`, `server-task.h` | +124 | +138 | base |
| 0002 tokenize the query once | `tools/server/server-common.*`, `server-context.cpp` | +65/-1 | +18 | 0001 |
| 0003 skip fully masked K/V blocks | `ggml-cuda/fattn-common.cuh`, `fattn-mma-f16.cuh` | +185/-29 | +110/-6 | base |
| 0004 whole tiles on sm_120 for short K/V | `ggml-cuda/fattn-common.cuh` | +3/-1 | | base |
| 0005 multi-key CUDA Graph cache & rerank buckets | `ggml-cuda/{common.cuh,ggml-cuda.cu}`, `common/common.cpp`, `tools/server/server-context.cpp` | +145/-25 | | 0001 |

The test lines of 0001 and 0002 are in `tools/server/tests/unit/test_rerank.py`, those of 0003 in
`tests/test-backend-ops.cpp`.

### 2.1 Share the query prefix in a request (0001)

A token in a llama.cpp batch can belong to several sequences. With a unified KV cache it is then stored once, in one
cell that all these sequences see. 0001 uses this to evaluate the shared prefix of a rerank request once:

- `handle_rerank_impl` computes the common token prefix of all prompts of the request, capped so that every prompt
  keeps at least one token of its own, which RANK pooling needs. It stores the prefix length and a group id (the id
  of the first task) in every task. The tasks stay independent tasks and are scheduled as in stock.
- In `update_slots`, the slot whose turn adds the last prefix token to the batch registers the batch entries that
  hold the prefix (and, if the prefix started in an earlier batch, how many of its tokens are already in the KV
  cache).
- A slot of the same request that starts later in the same batch joins: it copies the prefix cells that are already
  in the cache with `seq_cp`, adds its sequence id to the registered batch entries, and evaluates only its own
  tokens. `server_batch::render` writes the extra sequence ids into the batch.

There is no decode for the prefix alone and no minimum saving: two documents already share. Three conditions keep a
joined slot from holding the prefix cells longer than its own prompt needs:

- No other request has added entries to the batch since the prefix was registered.
- The rest of the slot's prompt fits in the batch, so the slot finishes in the same decode loop.
- The slot that registered the prefix is still processing.

Without the second condition, a joined document whose own tokens spilled into the next batch kept the prefix cells
until then. With a KV cache close to full this made an unrelated request fail with "Context size has been exceeded":
an 8-document request at `-c 1536 -np 4 -kvu -ub 256` failed every time, while stock completed it.

Sharing is on with causal attention, a memory module and a unified KV cache, and off in these cases:

- split KV (one stream per slot): a cell cannot belong to two streams;
- recurrent or hybrid memory: the state cannot branch at the end of the prefix;
- a sliding-window KV cache without `--swa-full`: a cell with two owners cannot be recycled;
- a draft model: the draft batch takes only the first sequence id of each token;
- a classifier that pools the mean of its rows (`<arch>.classifier.pooling_type` in the model file or in
  `--override-kv`): a prompt split across batches would be pooled per batch;
- requests with media files, and slots with an activated LoRA, whose adapter starts at a different position in each
  prompt.

Documents that start in a later batch than the prefix, for example because no slot was free, evaluate the prefix
again. Non-causal (BERT-style) rerankers keep the original path: their prefix states depend on the document.

The new tests compare each document's score in a shared request with its score when sent alone (in logit space,
with the tolerance that batching needs in stock as well, section 6), and check the evaluated and cached token counts
in `/metrics`: 8 and 3 slots; equal prompts whose prefix spans two batches, where a request of `k` prompts of `n`
tokens must evaluate exactly `n + k - 1` tokens; long documents in small batches and split KV, which must not share;
two and eight documents, which must skip exactly 66 and 462 tokens; concurrent requests; and the prompt cache.

### 2.2 Tokenize the query once (0002)

Stock tokenizes the full prompt, template and query included, for every document. 0002 splits the template at the
start of the line that contains `{document}`, tokenizes the part before it (template and query) once per request,
tokenizes the rest per document, and concatenates the tokens. The result equals tokenizing the whole prompt: the BPE
pre-tokenizer splits between a line break and the text after it, BPE merges stay inside pre-tokens, and special
tokens are split out first. This requires the `{document}` line to start with template text; if it starts with
whitespace or with `{document}` itself, a document that starts with a line break could merge with the one before
it, so such templates keep the stock path. The tokens of the first document are also compared with those of
`format_prompt_rerank`, the stock function, and any mismatch falls back to it. It runs only for text requests and
BPE vocabularies.

The test sends documents that start or end with line breaks or spaces, an empty document, special-token text and
template placeholders in the query and the documents, with one slot so that nothing is shared, and requires
bit-identical scores and equal token counts compared with requests of one document. During development 0002 cut
tokenization from 6.1 to 4.3 ms per N=32 request (the rest is the documents themselves), about 2% of the latency.

### 2.3 Skip fully masked K/V blocks in multi-sequence ubatches (0003)

The mask scan kernel `flash_attn_mask_to_KV_max` already computes, per query tile, where the visible columns end
(`KV_max`). 0003 extends the scan and leaves the FA main loop untouched.

**Scan.** For each query tile the scan also finds the first visible 256-column block (`KV_min`) and the longest run
of fully masked blocks between visible ones (the hole). It checks inner blocks in three steps, cheapest first: one
value per block (first row of the tile, first column of the block), which already confirms every visible block of a
causal sequence in one memory round trip; then the first row of the blocks still unconfirmed, several blocks per
warp; then a full check of the blocks whose first row is all `-inf`. Each step only marks blocks visible, so the
result equals the full check alone. The visibility bitmap (one bit per block) lives in the scan kernel's shared
memory. The scan writes two numbers per tile: `origin`, where the block order starts (after the hole, or at
`KV_min`, whichever skips more), and `pend`, the length of that order up to its last visible block.

**FA kernel.** Only the call site changes. Stock assigns blocks to CUDA blocks with stream-k and rotates each tile's
block order by the CUDA block's start, so that neighbouring CUDA blocks share K/V in L2. For a tile with blocks to
skip, 0003 drops the rotation, starts the block order at `origin`, and ends each CUDA block's range at `pend`. The
masked blocks end up at the back of the order and are cut off, the same mechanism stock uses to stop at `KV_max`.
`process_tile` and the K/V loop are unchanged. Tiles without blocks to skip, such as a single causal sequence, keep
the stock order and produce bit-identical results.

**Scope.** Only one hole per tile is skipped. In rerank batches (a shared prefix plus each document) and ordinary
multi-sequence batches a tile has at most one inner masked run; with more, the longest is skipped and the others are
computed as before. The search runs only where stock rotates: the MMA kernel with multi-stage K/V loading (GQA
models on Ampere or newer, `async_kv_preload` on the host side), one K/V slice, and at least 256 queries. Everywhere
else (no GQA, Turing, the vec and tile kernels, decode and small batches, several slices) the scan does only the
stock work and writes zeros. With a threshold of 1024 queries the last, partly filled ubatch of each rerank request
was no longer skipped, and throughput dropped from +63.9% to +58.9% on the dev half; at 256 it recovered and also
covers `-ub 512`.

**Tests.** New test-backend-ops cases put several sequences of unequal length into one K/V slice, optionally with a
shared prefix and with positions before the prefix that no query sees (so that the first visible block is not block
0 and both block orders are used); GQA ratios 2, 4 and 8 plus a set without GQA, which must not skip; K/V lengths of
12k and 20k, so that the bitmap spans several words; several sequences in one kv_rows list; and long single causal
sequences (4k, 8k, 32k) for performance. Existing case names are unchanged.

### 2.4 Whole tiles on sm_120 when K/V is short (0004)

With whole tiles each CUDA block computes complete output tiles and the hardware schedules them; stream-k instead
splits the work evenly by position before the mask scan cuts off the blocks past `KV_max`. Stock uses whole tiles
for scanned masks only on GB10. On the RTX 5080 whole tiles are faster when the K/V length is close to the query
count (the first ubatches of a prompt, multi-sequence ubatches) and slower on long contexts, where the last wave of
tiles is sparse. 0004 enables whole tiles on `GGML_CUDA_CC_BLACKWELL` when `n_kv <= 2 * n_q`; other GPUs are
unchanged.

### 2.5 Multi-key CUDA Graph cache and rerank shape bucketing (0005)

`ggml-cuda` at `b94959a` already supports CUDA Graph capture and replay (splitting ~900 kernels into 512-node chunks),
but keys its `cuda_graphs` map solely on `cgraph->nodes[0]` and requires two consecutive calls with identical node
properties before warmup completes. Because `llama-server` reuses the same compute-graph buffer across requests, any
change in prompt token count overwrites the single entry and triggers `CUDA graph warmup reset`. Under WSL2, falling
back to ~903 direct `cudaLaunchKernel` calls introduces 3.7 to 8.5 ms median dispatch overhead and 20 to 30 ms WDDM
queue spikes on N=1 requests.

0005 fixes both sides with +145/-25 lines:

- **Structural multi-entry LRU cache (`ggml-cuda`).** Replaces the single `const void *` key with a 64-bit FNV-1a
  structural signature over `cgraph->nodes[0]`, `n_nodes`, and each node's op, type, dimensions, and data pointers
  (exact `memcmp` verification in `ggml_cuda_graph_update_required` remains unchanged, so a hash collision cannot cause
  stale replay). Caps the cache at `GGML_CUDA_GRAPH_CACHE_SIZE` (default 64; ~2.3 MiB VRAM per captured bucket),
  evicting unwarmed one-shot entries (`instances.empty()`) before warm captured graphs, and extends the idle sweep from
  10 s to 60 s so hot buckets survive interleaved N=32 bursts.
- **Causal unified-KV rerank bucket padding (`common.cpp`, `server-context.cpp`).** Reserves one extra `seq_id`
  (`n_parallel`) when unified KV and RANK pooling are enabled (zero extra KV VRAM since `n_stream == 1`). Before
  `decode()`, causal unified-KV rerank sub-batches are padded in `batch.view` up to the next bucket in
  `{128, 192, 256, 384, 512, 768, 1024, 1536, 2048}` using `pad_seq_id` with `output = false` and immediately cleared
  via `llama_memory_seq_rm(mem, pad_seq_id, -1, -1)` after `decode()`. Because `pad_seq_id` is isolated by the causal
  mask, real slots never attend to pad tokens, `cls` pooling ignores `pad_seq_id`, `/metrics` counts only the real
  sub-batch length, and KV-pressure retries automatically fall back to unpadded execution. Toggleable with
  `LLAMA_RERANK_GRAPH_BUCKETS=0`.

## 3. Method

**Workload.** 40 ToolRet queries ([mangopy/ToolRet-Queries](https://huggingface.co/datasets/mangopy/ToolRet-Queries),
20 metatool and 20 apibank), each with 32 candidates: the labelled positives plus the most similar other tools of the
domain by word overlap, in a fixed shuffled order. Requests use N = 1, 8 or 32 of them. `scripts/rerank_bench.py
prepare` builds the file; queries alternate between a dev and a held-out half in each domain. The configuration was
chosen on dev; every number below is from the held-out half (20 queries).

**Servers.** llama-server runs Qwen3-Reranker-0.6B Q8_0 (ggml-org GGUF, revision a02f48b) with `-fa on -ngl 99 -c
32768 -ctk f16 -ctv f16` and, unless noted, `-np 32 -kvu -b 8192 -ub 2048` (rerank forces `n_batch = n_ubatch`, so
the batch is 2048). vLLM 0.34.0 (PyTorch 2.14, CUDA 13.2) serves the original bf16 checkpoint (Qwen/Qwen3-Reranker-
0.6B, revision e61197e) as a yes/no classifier, as vLLM's documentation describes, with its defaults (automatic
prefix caching, chunked prefill, CUDA graphs), `--max-model-len 8192` and `--gpu-memory-utilization 0.8`. For vLLM
the client applies the rerank template that llama-server reads from the GGUF file, so both servers score the same
prompt text and count the same tokens. The 4B model is Qwen/Qwen3-Reranker-4B (revision 22e6836), converted to
Q8_0 with llama.cpp's `convert_hf_to_gguf.py` at b94959a for llama-server and served in bf16 by vLLM.

**End-to-end statistics.** Each session runs every server once, and the order of the servers rotates from session
to session; 2 sessions of 5 rounds, each after a discarded warm-up round. A round sends every held-out query at
every N once, one request at a time, in a shuffled order, so each server and N has 200 requests. The P95 change gets
a 95% bootstrap interval that resamples queries (all rounds of a query together). Throughput is requests per second
of this sequential sending. Quality compares each candidate's score, the top-1 candidate and nDCG@10 with stock.
Stock itself changes scores with the batch composition: the same 8 documents sent together instead of one at a time
move by up to 0.33 in logit space, and single candidates of 32 by up to 0.62 (section 6).

In a first run of the held-out A/B, the 0.6B vLLM server was about five times slower than in every other run (P50
at N=1 31 ms against 6 ms) and stalled for 4 to 5 s on 37 of 600 requests, also in the run without prefix caching.
A short vLLM run right after gave the usual latencies. That A/B and the run without prefix caching were repeated
and the numbers below come from the repeat; the llama.cpp results of the first run agree with it (N=32 throughput
+80.1% against +81.9%).

**Kernels.** `test-backend-ops perf` on FA shapes of Qwen3-0.6B (head dim 128, 16 Q heads, 8 KV heads); each case
runs all builds back to back with the order rotated every repetition. Whole-model prefill uses `llama-bench` with the
same rotation. The RTX 5080 runs long kernels near its 340 W limit at about 2.7 GHz, single samples swing by about
5%, and with 6 repetitions differences below 2% cannot be resolved. These two measurements ran with an earlier
version of 0001; neither `llama-bench` nor `test-backend-ops` contains server code.

**Environment.** RTX 5080 16 GB (sm_120), Windows 11 driver 617.42, WSL2 (kernel 6.18), CUDA 13.0 for llama.cpp.
Under WSL2 a kernel launch costs about 10 us of host time, so launch-bound phases are slower than on native Linux.

## 4. Results

### 4.1 End to end

All four patches against stock, held-out, `results/ab-holdout/ab-stock-all.json`:

| N | Scope | P50 stock -> patched | P95 change (95% CI) | Throughput | Top-1 agreement |
| --- | --- | --- | --- | --- | --- |
| 32 | all | 180.9 -> 79.5 ms | -37.0% (-38.2%, -31.6%) | +81.9% | 99% |
| 32 | metatool | 92.6 -> 32.5 ms | -78.7% (-81.6%, -59.8%) | +207.3% | 98% |
| 32 | apibank | 192.1 -> 129.8 ms | -36.7% (-38.1%, -30.1%) | +49.9% | 100% |
| 8 | all | 40.2 -> 28.1 ms | -38.5% (-46.0%, -33.5%) | +57.7% | 100% |
| 1 | all | 13.3 -> 14.5 ms | +10.5% (-0.0%, +26.9%) | -7.2% | 100% |

At N=32 nDCG@10 changes by -0.0035. The top-1 candidate differs from stock in 2 of 200 requests, both of the query
`metatool_which_query_142`, whose two best candidates score 0.00067 and 0.00044 in stock. The largest score
difference is 0.21, on a candidate whose score moves as much in stock when the same documents are batched
differently (section 6).

At N=1 there is nothing to share and the scores are identical. The latency difference of this run is within the
variation between sessions: a separate run of 1,600 single-document requests per build (4 sessions of 20 rounds,
`results/ab-holdout/n1-only.txt`) gave the patched server 1.3% lower throughput and a 3.8% lower P95 (95% CI
-6.8% to -1.2%) than stock; the CUDA patches alone -3.4% and the server patches alone -1.6% throughput.

With 0001 the server evaluates 39.7% fewer prompt tokens at N=32 (141,547 -> 85,320 for one round of the 20
held-out queries, `results/ab-holdout/prompt-tokens-n32.txt`) and 38.7% fewer over all sizes of the full run
(898,150 -> 550,964).

### 4.2 Contribution of each part

Same sessions; "server" is 0001 and 0002, "CUDA" is 0003 and 0004 (`results/ab-holdout/`):

| N=32 | P50 | P95 change (95% CI) | Throughput |
| --- | --- | --- | --- |
| stock -> server | 180.9 -> 89.2 ms | -26.8% (-29.2%, -20.7%) | +60.7% |
| stock -> CUDA | 180.9 -> 150.8 ms | -17.5% (-19.0%, -14.1%) | +20.1% |
| stock -> all | 180.9 -> 79.5 ms | -37.0% (-38.2%, -31.6%) | +81.9% |

At N=8 the server patches give +48.4% throughput (P95 -33.8%) and the CUDA patches +10.5% (P95 -5.2%, CI -18.3% to
+2.6%). With the CUDA patches alone, 95% of the score differences at N=32 are at most 0.0001.

### 4.3 Against vLLM

Same sessions, P50 / P95 in ms (`results/ab-holdout/ab-stock-vllm.json`, `ab-all-vllm.json`):

| N | stock | patched | vLLM |
| --- | --- | --- | --- |
| 1 | 13.3 / 29.7 | 14.5 / 32.8 | 6.0 / 14.9 |
| 8 | 40.2 / 59.0 | 28.1 / 36.3 | 17.8 / 25.6 |
| 32 | 180.9 / 219.8 | 79.5 / 138.5 | 39.5 / 49.6 |

vLLM serves this workload about twice as fast as patched llama.cpp: at N=32 its throughput is 100% higher than
patched and 265% higher than stock, at N=8 36% higher than patched. vLLM is also faster at N=1, where nothing is
shared: it replays CUDA graphs, while llama.cpp launches about 750 kernels per decode at about 10 us each under WSL2.

Most of vLLM's lead comes from its prefix cache. In a separate session without it (`--no-enable-prefix-caching`,
`results/configs/vllm-noapc-stock-vllm-noapc.json`), vLLM's N=32 P50 was 133.2 ms against 170.0 ms for stock in
that session, slower than patched llama.cpp. Scores agree: at N=32 the top-1 document matches stock for every
request, the largest score difference is 0.26 (bf16 against Q8_0 weights) and nDCG@10 changes by -0.003.

### 4.4 Qwen3-Reranker-4B

Same protocol with the 4B model (`results/model-4b/`):

| N=32 | stock | patched | vLLM |
| --- | --- | --- | --- |
| P50 | 614.7 ms | 266.9 ms | 256.7 ms |
| P95 | 733.2 ms | 519.1 ms | 625.3 ms |
| Throughput against stock | | +71.6% | +41.7% |

The patches cut the N=32 P95 by 29.2% (CI -29.9% to -21.9%) and raise N=8 throughput by 67.7%. Patched llama.cpp
completes N=32 requests 21% faster than vLLM and N=8 requests 7% faster; at N=8 vLLM has the lower median (52.5
against 67.8 ms) and the longer tail (P95 165.2 against 129.8 ms). With this model the work is compute-bound, and
llama.cpp's int8 kernels for Q8_0 weights do less work than vLLM's bf16 ones, so this comparison mixes the weight
format with the frameworks.

### 4.5 Other server configurations

All four patches against stock (`results/configs/`):

| Configuration | stock N=32 P50 | N=8 throughput | N=32 throughput | N=32 P95 (95% CI) |
| --- | --- | --- | --- | --- |
| `-np 32 -kvu -ub 2048` (section 4.1) | 180.9 ms | +57.7% | +81.9% | -37.0% (-38.2%, -31.6%) |
| `-np 32 -kvu -ub 512` | 236.6 ms | +33.9% | +34.2% | -7.5% (-14.8%, +1.5%) |
| server defaults (4 slots, unified KV, `-ub 512`) | 262.8 ms | +21.4% | +20.1% | -8.9% (-24.9%, -1.7%) |
| `-np 32 -ub 2048`, split KV | 450.2 ms | -4.1% | -1.5% | +5.3% (-5.0%, +12.2%) |

- With a 512-token batch fewer documents fit after the end of the prefix, so fewer share it: the server evaluates
  25.2% fewer prompt tokens than stock with `-np 32 -ub 512` and 22.2% fewer with the defaults, against 38.7% with
  `-ub 2048`. With `-ub 512` the shorter metatool prompts still gain a lot (N=32 P95 -63.5%) and the longer apibank
  prompts little (-3.1%), so the P95 of all requests changes by an amount the interval does not resolve.
- With split KV, which llama-server uses whenever `-np` is set without `-kvu`, stock is about 2.5 times slower at
  N=32 than with a unified cache. The patched builds share nothing there: they evaluate the same prompt tokens as
  stock and return the same scores, and the differences above are variation between sessions in this slow
  configuration, which the query bootstrap does not cover.

### 4.6 Open loop

Poisson arrivals of held-out N=32 requests, 40 s per rate, latency including queueing (`scripts/openloop.sh`,
`results/openloop/`). "Completed" is the number of successful requests divided by the time until the last response,
so under overload it approaches the capacity:

| Arrival rate (/s) | 2 | 4 | 6 | 8 | 10 | 12 |
| --- | --- | --- | --- | --- | --- | --- |
| stock completed (/s) | 1.94 | 4.54 | 5.73 | 7.65 | 7.61 | 7.39 |
| stock P50 / P95 | 176 / 377 ms | 225 / 698 ms | 290 / 896 ms | 3.4 / 6.0 s | 4.3 / 11.2 s | 14.6 / 28.5 s |
| patched completed (/s) | 1.95 | 4.59 | 5.75 | 8.75 | 9.74 | 12.75 |
| patched P50 / P95 | 96 / 173 ms | 118 / 249 ms | 122 / 271 ms | 142 / 488 ms | 157 / 519 ms | 345 / 949 ms |

Stock saturates at about 7.6 requests per second. With the patches every rate of the sweep completes; at 12 per
second the P95 is 0.95 s. The arrivals are random, so the completed rate can exceed the nominal one.

### 4.7 Mixed request sizes

N=32 requests at 2 per second while N=8 requests arrive at the given rate (`scripts/mixed_load.sh`,
`results/mixed/`), P50 / P95:

| N=8 rate | stock N=8 | stock N=32 | patched N=8 | patched N=32 |
| --- | --- | --- | --- | --- |
| 10/s | 58 / 246 ms | 258 / 751 ms | 30 / 62 ms | 115 / 291 ms |
| 20/s | 118 / 694 ms | 0.38 / 3.7 s | 31 / 91 ms | 126 / 402 ms |
| 30/s | 2.0 / 7.0 s | 3.4 / 7.1 s | 40 / 181 ms | 145 / 706 ms |
| 40/s | 14.3 / 31.0 s | 20.2 / 31.8 s | 76 / 328 ms | 230 ms / 1.36 s |

The patched server is faster for both sizes at every rate. At 40 per second stock is overloaded (it completes 23.2
N=8 requests per second), while the patched server keeps up with all arrivals (41.9 per second). Each point is one
run of 40 seconds.

### 4.8 FA kernel

Change of the FA time (scan, kernel and stream-k fixup) with 0003 and 0004 against stock
(`scripts/fa_kernel_ab.sh`, rotated order, 6 repetitions; median and bootstrap 95% CI of the median;
`results/kernel/`). The stock build carries the test part of 0003, so both builds run the same cases:

| K/V x queries | Mask | Stock (us) | Change |
| --- | --- | --- | --- |
| 2048 x 2048 | 9 sequences | 315.5 | -68.7% [-69.2, -67.9] |
| 2304 x 2048 | 9 sequences after a 96-token shared prefix | 359.8 | -59.5% [-60.8, -59.1] |
| 2048 x 2048 | 1 causal sequence | 317.0 | -26.3% [-26.9, -25.7] |
| 4096 x 2048 | 1 causal sequence | 602.0 | -11.6% [-12.4, -11.0] |
| 4096 x 1024 | 1 causal sequence | 320.2 | +0.9% [-0.1, +1.3] |
| 8192 x 2048 | 1 causal sequence | 1153.8 | +0.8% [+0.0, +1.7] |
| 8192 x 1024 | 1 causal sequence | 607.8 | +0.5% [+0.0, +1.3] |
| 32768 x 2048 | 1 causal sequence | 4362.8 | +0.7% [+0.5, +1.0] |
| 32768 x 1024 | 1 causal sequence | 2235.5 | +0.4% [+0.1, +0.8] |

Multi-sequence ubatches gain from 0003; single causal sequences whose K/V length is at most twice the query count
gain from 0004. Longer single sequences, which neither patch speeds up, show the cost of 0003's search: +0.4% to
+0.9%. During development, 24 rotated repetitions with builds that each contained half of 0003 attributed about a
quarter of this cost to the longer scan and the rest to the call site; those runs are not archived. `ptxas -v`
reports the same registers and spills for the kernel as stock (255 registers, 76 bytes of spill stores, 180 bytes of
spill loads) and the PTX main loop is unchanged, so the call-site share most likely comes from instruction scheduling
or code layout.

### 4.9 Whole-model prefill

`llama-bench`, single sequence, `-ub 2048 -b 2048`, 8 rounds with rotated order, median [min, max] of the per-round
changes against stock (`results/prefill/prefill-ub2048.txt`):

| Prompt | Stock (t/s) | 0004 alone | 0001 to 0004 |
| --- | --- | --- | --- |
| 512 | 44025 | -1.6% [-3.9, +6.2] | -1.3% [-5.4, +0.2] |
| 1024 | 63916 | +4.5% [+1.8, +5.7] | +4.8% [+1.9, +5.0] |
| 2048 | 62747 | +7.6% [+6.3, +8.3] | +7.6% [+4.0, +8.4] |
| 4096 | 57046 | +7.3% [+6.7, +7.5] | +6.8% [+5.2, +7.5] |
| 8192 | 48115 | +2.9% [+2.6, +3.2] | +2.2% [+1.5, +2.6] |
| 16384 | 35949 | +1.1% [+0.9, +1.5] | +0.4% [+0.3, +0.9] |
| 32768 | 23608 | +0.4% [+0.2, +0.5] | -0.3% [-0.4, -0.2] |

0004 speeds up prefill with large ubatches, most for prompts of 1k to 4k tokens. At 8k tokens and more the full set
falls behind 0004 alone by 0.7%, which is the cost of 0003's search on long single sequences; at 32k it is 0.3%
slower than stock. With the default `-ub 512` (`prefill-ub512.txt`) the medians lie between -4.2% and +2.0% with
wide per-round ranges, so no change is measurable: only the first two ubatches of a prompt satisfy
`n_kv <= 2 * n_q`.

### 4.10 Nsight Systems 0.6B timeline attribution and FA kernel breakdown

To quantify how much of the 0.6B gap comes from kernel-launch overhead versus compute or cross-round prefix caching,
we profiled `all` (0001 to 0004, Q8_0) and vLLM 0.34.0 (bf16, PIECEWISE graphs) on dev-set inputs with Nsight Systems
2026.6.1 (`--cuda-graph-trace=node`, `scripts/nsys_rerank.sh`, `scripts/nsys_analyze.py`, `results/profile/`), paired
with matched no-profiler runs.

**N=1 timeline decomposition (median ms, steady-state for fixed shape):**

| Engine & case | Wall P50 (no-prof) | Wall P95 (no-prof) | `nsys` GPU Active | `nsys` Idle in Span | `nsys` Host Pre+Post | Kernels / Req | Graph Replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| llama.cpp `all`, fixed 189 tok | 7.17 | 7.27 | 5.48 | 0.58 | 1.78 | 903 (2 graph launches) | 100% |
| llama.cpp `all`, alternating 102/207 tok | 10.70 | 14.47 (27.5 max) | 5.07 | 8.79 | 1.43 | 903 (903 direct) | 0% |
| llama.cpp `all`, dev `metatool` (101 to 147 tok) | 10.28 | 12.21 | 4.53 | 4.06 | 1.60 | 903 (903 direct) | 0% |
| llama.cpp `all`, dev `apibank` (219 to 260 tok) | 11.69 | 11.91 | 6.21 | 7.20 | 1.54 | 903 (903 direct) | 0% |
| llama.cpp `all + 0005`, dev `metatool` (bucketed) | 7.1 (holdout) | 10.2 (holdout) | 4.92 | 0.61 | 1.24 | 903 (2 graph launches) | 100% |
| llama.cpp `all + 0005`, dev `apibank` (bucketed) | 10.1 (holdout) | 12.0 (holdout) | 6.21 | 0.75 | 1.61 | 903 (2 graph launches) | 100% |
| vLLM APC-OFF + PIECEWISE Graph, fixed 189 tok | 6.22 | 14.57 | 2.49 | 0.90 | 3.32 | 281 | 100% |
| vLLM APC-OFF + PIECEWISE Graph, dev `metatool` | 9.51 | 13.13 | 2.37 | 1.93 | 3.75 | 281 | 100% |
| vLLM APC-OFF + PIECEWISE Graph, dev `apibank` | 9.18 | 11.23 | 3.48 | 2.21 | 3.99 | 253 | 100% |
| vLLM APC-OFF + `--enforce-eager`, fixed 189 tok | 11.08 | 13.28 (27.1 max) | | | | eager | 0% |
| vLLM APC-ON + PIECEWISE Graph, fixed 189 tok | 5.60 | 5.64 | 1.89 | 0.81 | 3.51 | 281 | 100% |

The two `all + 0005` rows come from the second pass of a later trace of the five-patch build
(`results/profile/nsys_llama_p2_buckets.txt`); their wall-clock columns are the held-out P50 and P95 of section 4.11.

The vLLM `nsys` columns leave out attention. In both vLLM traces the steady-state request bursts (253, 281 or 309
kernels) contain no FlashAttention kernels; `flash_fwd_splitkv_kernel` appears only in the bursts recorded during
startup. The vLLM GPU-active times and kernel counts are therefore lower bounds. The llama.cpp counts include the FA
kernels, so the per-request GPU-active columns of the two engines cannot be compared directly.

Three findings stand out:

- **Launch/dispatch bubbles cause both the N=1 P50 gap and the 28 to 33 ms P95 tail.** On variable-length N=1 inputs,
  `all` spends 4.06 to 8.79 ms median (and up to 30.4 ms on WDDM queue spikes) waiting between 903 direct launches while
  `gpu_active` stays constant at 4.4 to 6.2 ms. Replaying a 2-chunk CUDA Graph cuts in-span idle to 0.58 to 0.75 ms and
  eliminates the bimodal tail. vLLM `--enforce-eager` shows the same 27 ms spikes under WSL2.
- **N=32 gap is dominated by cross-round APC on `apibank`.** On cold `N=32 / apibank` requests (unseen query prefix +
  documents), `all` (122.4 ms no-prof, 127.8 ms `nsys`) is faster than vLLM APC-OFF (144.5 ms) and vLLM APC-ON cold
  (143.4 ms `nsys`). Repeating the exact same `apibank` request triggers vLLM cross-request full-prompt APC, dropping
  vLLM from 143.4 ms to 43.0 ms (`results/profile/nsys_vllm_apc_on_graph.client.jsonl`), which matches the 41.4 ms
  recorded in the 5-round held-out run. A later trace of the five-patch build
  (`results/profile/nsys_llama_p2_buckets.txt`) served N=32 `metatool` requests in 27.8 to 29.2 ms once their buckets
  were captured (736 kernels, 2 graph launches); the first two requests, before and during capture, took 36.6 and
  46.3 ms. vLLM APC-ON took a median of 52.4 ms on the cold `metatool` requests of the first trace and 38.4 ms (P50)
  in the held-out runs. These are separate runs, and the prompts of the later trace are 64 tokens longer per request,
  so this comparison is indicative only.
- **FA per-kernel `nsys` breakdown (`results/profile/fa_nsys_breakdown.txt`, `MODE=nsys scripts/ncu_fa.sh`).** Kernel
  times in us on `test-backend-ops` (`stock` vs `all` = 0003 + 0004). `test-backend-ops perf` replays CUDA Graphs and
  this capture did not trace graph nodes, so only the launches outside graph replay were recorded: one per kernel at
  `kv=8192` and four at the other shapes, whose medians are shown. The rows show how a launch splits into its three
  kernels; the rotated A/B of section 4.8 measures the timing differences.

| Shape | Build | `mask_to_KV_max` (us) | `flash_attn_ext_f16` (us) | `stream_k_fixup` (us) | Sum (us) | Fixup launches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `kv=2304, nb=2048, seqs=9, prefix=96` | stock | 5.23 | 327.05 | 12.53 | 344.81 | 4 |
| `kv=2304, nb=2048, seqs=9, prefix=96` | all | 7.90 | 126.36 | 0.00 | 134.26 (-61.1%) | 0 |
| `kv=2048, nb=2048, seqs=1, prefix=0` | stock | 4.30 | 286.60 | 12.42 | 303.32 | 4 |
| `kv=2048, nb=2048, seqs=1, prefix=0` | all | 4.59 | 222.36 | 0.00 | 226.95 (-25.2%) | 0 |
| `kv=8192, nb=2048, seqs=1, prefix=0` | stock | 7.78 | 1080.44 | 12.96 | 1101.18 | 1 |
| `kv=8192, nb=2048, seqs=1, prefix=0` | all | 11.65 | 1091.20 | 12.99 | 1115.84 (+1.3%) | 1 |

  In the single recorded `kv=8192` launch, the scan is 3.87 us slower and the main kernel 10.76 us slower than stock
  (+14.7 us in total). Over the rotated repetitions of section 4.8 the FA time at 8192 x 2048 changed by
  +0.8% [+0.0, +1.7].
  Hardware-counter metrics via Nsight Compute (`scripts/ncu_fa.sh`, `MODE=ncu`) require enabling GPU Performance
  Counters for all users in the Windows NVIDIA Control Panel (`ERR_NVGPUCTRPERM` under WSL2; see section 7).

### 4.11 Shape-bucketed CUDA Graph replay (0005)

Frozen held-out A/B comparing `all` (0001 to 0004) against `graph` (0001 to 0005) in the same rotated sessions
(2 sessions of 5 rounds, profiler off, `results/cuda-graph/ab-all-graph.json`), plus cross-checks against the
`stock` and `vLLM` (APC ON) held-out runs recorded in the earlier sessions of sections 4.1 and 4.3
(`results/cuda-graph/cross-compare.txt`):

| N | Scope | `all` P50 / P95 (ms) | `graph` P50 / P95 (ms) | `all -> graph` P95 (95% CI) | `all -> graph` Thru | `vLLM` (APC ON, earlier sessions) P50 / P95 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| 1 | all | 11.4 / 29.0 | **8.5 / 11.3** | -61.0% (-64.6%, -36.5%) | **+52.6%** | 6.0 / 14.9 |
| 1 | metatool | 10.2 / 19.2 | **7.1 / 10.2** | -46.8% (-73.4%, -37.3%) | **+66.2%** | 6.4 / 14.9 |
| 1 | apibank | 12.3 / 30.5 | **10.1 / 12.0** | -60.8% (-63.5%, -31.9%) | **+42.4%** | 6.0 / 14.8 |
| 8 | all | 26.0 / 39.8 | **23.4 / 37.2** | -6.5% (-47.1%, +180.5%) | +10.6% | 17.8 / 25.6 |
| 8 | metatool | 15.1 / 34.5 | **12.4 / 17.0** | -50.9% (-66.5%, -19.8%) | **+42.9%** | 17.2 / 24.7 |
| 8 | apibank | 28.7 / 65.4 | 30.4 / 109.9 | +68.0% (-64.1%, +239.7%) | -1.9% | 18.2 / 25.6 |
| 32 | all | 117.7 / 219.3 | **112.4 / 201.3** | -8.2% (-22.8%, +4.9%) | +6.9% | 39.5 / 49.6 |
| 32 | metatool | 31.8 / 164.6 | **29.0 / 146.3** | -11.2% (-40.1%, +17.1%) | +12.5% | 38.4 / 49.1 |
| 32 | apibank | 124.1 / 272.1 | **122.5 / 226.1** | -16.9% (-26.6%, +2.6%) | +4.9% | 41.4 / 50.2 |

- **The comparison with vLLM crosses sessions.** vLLM was not rerun here; its column repeats the runs of section 4.3.
  Between those sessions and these, the four-patch build's N=32 P50 moved from 79.5 to 117.7 ms, and the query
  bootstrap does not cover that variation, so the differences below are indicative only. `graph` cuts N=1 P95 by 61.0%
  against `all` (62.0% against the recorded `stock`), to 11.3 ms (10.2 ms `metatool`, 12.0 ms `apibank`), below
  vLLM's 14.9 ms, while vLLM keeps the lower N=1 median (6.0 against 8.5 ms). On `N=1 / metatool`, `graph` throughput
  is 7.3% above vLLM's. On `N=8 / metatool`, `graph` has the lower P50 (12.4 vs 17.2 ms) and P95 (17.0 vs 24.7 ms) and
  29.5% higher throughput; on `N=32 / metatool` it has the lower P50 (29.0 vs 38.4 ms) and the higher P95 (146.3 vs
  49.1 ms).
- **Prompt tokens, top-1 agreement and VRAM.** Both `all` and `graph` evaluate exactly 550,964 prompt tokens per
  session; all 12 `test_rerank.py` server tests pass; `top-1` agreement against `stock` is 100% at N=1, N=8, and N=32
  (`dNDCG@10 = +0.0002` at N=32; N=1 `max|ds| = 0.0041`, `metatool` `0.0000`). Capturing 6 distinct buckets adds +14 MiB
  of GPU VRAM (~2.3 MiB per bucket), and LRU eviction under `GGML_CUDA_GRAPH_CACHE_SIZE=4` bounds the delta back to
  +6 MiB.
- At N=8 on APIBank, six of 100 five-patch requests and four of 100 four-patch requests took over 100 ms. The P95
  increase appeared in both sessions. The request logs record HTTP latency and leave the cause of those stalls open.

### 4.12 Isolating the effect of rerank padding

On November 25 we repeated the mixed N=1, 8 and 32 workload on the same RTX 5080. The development comparison used
four patches (A), five patches with padding off (B) and the same five-patch executable with
padding on (C). Each of the six sessions used a different server order, a fresh server per configuration, one
discarded warm-up round and ten measured rounds. The client sent one request at a time with the profiler off.
The runs used persistent WSL storage for the HTTP request records and server logs. Both source trees matched the
patch series at `b94959a`, and both CUDA builds used `120a-real`, GCC 14.4 and Release mode. Their CMake settings
differed for building examples, OpenSSL and the prebuilt UI. The clients used localhost HTTP.

On the ten APIBank dev queries at N=8, pooled P95 was 45.7 ms for A, 44.4 ms for B and 38.7 ms for C.
Turning padding on reduced P95 by 12.8% on the same binary (95% paired query-bootstrap interval, 3.8% to 35.5%
lower). Padding improved P95 in each session. In session order, B measured 44.0, 43.8, 57.1, 40.5, 44.5 and
44.2 ms, and C measured 38.5, 38.8, 39.0, 38.5, 38.6 and 38.1 ms. Each configuration completed 600 APIBank N=8
requests and all finished below 100 ms. For N=1 over both domains, P95 fell from 32.3 ms on A to 10.7 ms on C.
We carried the existing padding rule into holdout. [Dev comparison](../results/graph-tail/dev.json) ·
[Raw development runs and settings](../results/graph-tail/dev.tar.gz)

Padding changed the top result on one of the 20 development queries at N=8. For `apibank_query_24`, A and B
ranked tool 33 (0.01571) just above the labeled tool 23 (0.01538). C placed tool 23 first (0.01761) in all 60
repetitions. At N=32 every development query retained the same top result. [Development requests](../results/graph-tail/dev.tar.gz)

**Keep padding enabled by default for this configuration.** On holdout, APIBank N=8 P95 fell 6.0%
(95% interval, 4.0% to 7.7% lower), while the median rose from 28.0 to 29.6 ms. Each server completed 400 such
requests with zero over 100 ms. The four session P95s were 33.1, 32.6, 32.5 and 32.4 ms for A, and 30.6, 30.5,
30.8 and 30.7 ms for C. Single-document P95 fell 69.2%. Both results met the preselected thresholds of at most a
10% APIBank P95 increase at the upper confidence bound and at least a 30% single-document P95 reduction.
The slower APIBank tail in section 4.11 did not recur, so its cause remains unresolved.
[Held-out comparisons](../results/graph-tail/holdout.json)

| Candidates | Holdout queries | Four patches P50 / P95 (ms) | Five patches P50 / P95 (ms) | Four patches (candidates/s) | Five patches (candidates/s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | All | 20.1 / 33.7 | 8.3 / 10.4 | 48.6 | 120.3 |
| 1 | MetaTool | 17.9 / 31.9 | 6.9 / 10.0 | 50.3 | 139.0 |
| 1 | APIBank | 24.0 / 34.2 | 9.8 / 10.4 | 46.9 | 106.0 |
| 8 | All | 27.0 / 36.0 | 21.7 / 30.5 | 310.2 | 397.3 |
| 8 | MetaTool | 19.3 / 36.5 | 12.2 / 16.5 | 349.6 | 634.6 |
| 8 | APIBank | 28.0 / 32.6 | 29.6 / 30.7 | 278.8 | 289.2 |
| 32 | All | 74.7 / 130.7 | 72.0 / 121.2 | 418.6 | 443.2 |
| 32 | MetaTool | 30.3 / 41.8 | 28.4 / 35.6 | 997.9 | 1100.2 |
| 32 | APIBank | 119.5 / 133.0 | 115.6 / 123.6 | 264.8 | 277.5 |

All 4,800 holdout requests returned one valid score per candidate. At N=8, top-1 agreed on 800/800 requests and
mean nDCG@10 moved from 0.9006 to 0.8992. At N=32, top-1 agreed on 796/800 and mean nDCG@10 rose from 0.7564
to 0.7582. All four disagreements were on `metatool_which_query_142`, the same pair of tools seen in section 4.11.
On the five request orders shared with that campaign, all 1,200 five-patch score vectors exactly matched an earlier
record for the same query, size and order. The five additional orders produced two previously unseen N=32 query-level
nDCG values. In both cases A and C agreed at the affected round. [Raw holdout runs and settings](../results/graph-tail/holdout.tar.gz)

### 4.13 CUDA Graph padding under concurrent mixed load

The 0.6B server received two independent Poisson request streams on the RTX 5080. The large stream sent
32 documents per request at a nominal 2 requests/s. The small stream sent eight documents per request at
30 or 40 requests/s. Each of three sessions used a different arrival seed and measured each build for 75 s per rate. A single client clock
scheduled both streams, with the same arrival times, queries and candidate lists for every build in a session.
The three server orders were ABC, BCA and CAB, using the configurations from section 4.12. Each server restarted
between configurations. Each load point followed an eight-second mixed warm-up and ran until all responses returned.
[Benchmark runner](../scripts/graph_mixed_ab.sh) · [Load generator](../scripts/graph_mixed_load.py)

Latency starts at the scheduled arrival and ends after the client checks that every candidate has one finite
score in range. P95 uses successful requests. Completion rate divides their count by the shared observation window
for both streams, including time spent draining queued requests after the 75-second arrival period.

**Keep padding enabled for a server that also handles isolated requests. For sustained 40/s eight-document traffic
where 32-document P95 sets the service target, use `LLAMA_RERANK_GRAPH_BUCKETS=0` on the five-patch build.**
At that load, padding raised large-request P95 from 889 to 924 ms (+4.0%) and lowered small-request P95 from
233 to 230 ms (−1.3%). Large-request P95 rose in all three sessions, by 2.2%, 6.4% and 1.4%. The complete
five-patch build at its default still improved P95 over the four-patch baseline in all four comparisons below.
At the lighter load, the direction of the same-binary padding effect varied by session.
[Pooled and per-session results](../results/graph-mixed-load/summary.json)

| N=8 arrivals/s | Documents per request | Four patches P50 / P95 (ms) | Five, padding off P50 / P95 (ms) | Five, padding on P50 / P95 (ms) | Completed requests/s, four / off / on |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 8 | 43 / 150 | 33 / 129 | 34 / 128 | 29.41 / 29.41 / 29.41 |
| 30 | 32 | 140 / 477 | 130 / 415 | 132 / 430 | 2.03 / 2.03 / 2.03 |
| 40 | 8 | 66 / 279 | 53 / 233 | 54 / 230 | 39.54 / 39.55 / 39.55 |
| 40 | 32 | 213 / 947 | 187 / 889 | 175 / 924 | 2.03 / 2.03 / 2.03 |

All 49,335 measured requests completed with valid scores, with zero failures in every configuration and size.
Each configuration received 457 large requests at each rate and 6,621 or 8,910 small requests, respectively.
The client started requests within 0.73 ms of schedule at P95 in every session, size and configuration, and every
queue drained within 0.31 s after the arrival window. The busiest-load large-request P95 with padding off ranged
from 581 to 1,012 ms over the three schedules. The paired comparisons above hold those arrival times fixed.
[Raw requests, launch settings and server logs](../results/graph-mixed-load/runs.tar.gz)

### 4.14 End-to-end tool selection

A Qwen3-8B planner and the 0.6B reranker shared the RTX 5080 on a 32-tool SQLite task. Replacing the stock
reranker with five patches cut warm-cache end-to-end P95 from 375.6 to 314.3 ms and preserved every generated
tool call and returned value on 64 paired attempts. The direct planner used less memory and had the lowest median.
[Agent benchmark, results and reproduction](tool-agent.md#results-on-the-rtx-5080)

## 5. Design notes

**Why the prefix is not a task of its own.** An earlier version of 0001 (repository commit 0eff827) used the parent
and child tasks that llama-server has for `/v1/systemone`
([ggml-org/llama.cpp#29818](https://github.com/ggml-org/llama.cpp/pull/29818)): a parent evaluated the prefix in a
decode of its own and copied its cells to the children. That decode cost about 13 ms under WSL2, so a group shared
only if it saved at least one ubatch of tokens, and N=8 requests did not share at all (N=8 throughput +17.5% for
all patches). A group also started only when all its slots were free at once: under mixed load at 40 N=8 requests
per second the N=32 requests waited for 32 free slots, and their P95 reached 43 s. Evaluating the prefix in the
same batch as the documents removes the extra decode, the threshold and the waiting; the cost is that documents
starting in a later batch evaluate the prefix again.

**Why all skipping happens before the main loop.** The first version of 0003 kept a bitmap of visible blocks and
looked it up inside the K/V loop. It worked, but made single-sequence prefill 3.6% to 7.4% slower at kernel level.
The MMA kernel already uses all 255 registers and spills; in a controlled experiment every extra value kept alive
from one loop iteration to the next added about 0.8%. A copy of the stock loop for tiles without holes did not help
either (+2.9% to +4.8%), because registers are allocated per function. The final design therefore decides
everything in the scan and at the call site, and the loop is the stock loop.

**Why tiles with holes are not rotated.** Shifting the block order to start after the hole was not enough: stock
rotates each CUDA block's range again for L2 sharing, which put the hole in the middle of the ranges where it cannot
be cut. A small Python model of the stream-k split reproduced the measured busiest-block counts (196 blocks for stock
and for the shifted order, 49 with the hole skipped) and showed that tiles with blocks to skip must not rotate.

**Stream-k imbalance in stock.** The same model shows that stock is unbalanced on a single causal sequence: at
2048 x 2048 the busiest CUDA block computes 196 blocks while the mean is 110, because stream-k divides positions
evenly and positions past `KV_max` cost nothing. 0004 gets most of a balanced split on these shapes by letting the
hardware schedule whole tiles; a stream-k split by visible work would also need changes to the fixup.

**Scan cost.** Checking each inner block with a full-block test that needs two `__syncthreads` raised the scan time
at 32k context from 7.5 to 150 us. Reading the first rows warp-parallel brought it to 25 us, and the
one-value-per-block first step to about 15 us (11 to 12 us at 8k), while multi-sequence scans stay at about 6.5 us.

## 6. Correctness

- **FA numerics.** All 4,464 `FLASH_ATTN_EXT` cases of test-backend-ops, compared with the CPU backend, pass on a
  build of b94959a with the patches, including the new multi-sequence, shared-prefix, leading-hidden-position and
  multi-word cases and the kv_rows cases with several sequences in one list (`results/tests/`).
- **The tests reach the skipping paths.** During development three deliberately injected errors were each caught
  by the new cases: ending every CUDA block one K/V unit early, shortening the order after the hole by one block,
  and shortening the order from `KV_min` by one block. The cases without GQA passed under all three, as they should,
  since that kernel does not skip.
- **Server tests.** The 12 new tests in `test_rerank.py` pass on the patched build. On stock the 4 tests that expect
  sharing fail on the token counts, as they should, and the others pass. They load Qwen3-Reranker-0.6B, so they are
  marked `slow`; upstream's other rerank tests use a non-causal model, which never shares. During development a
  temporary assertion required every finished rerank task's sequence to span exactly the positions of its prompt;
  it held through the tests, the benchmark load and the mixed load.
- **Scores.** Sharing changes how sequences are batched, which changes rounding (`results/tests/score-batching.txt`).
  Sent together instead of one at a time, the 32 documents of a request move by up to 0.62 in logit space in stock
  and by up to 0.77 with the patches, with nearly the same distribution (P95 0.25 and 0.23). The largest change, on
  `apibank_query_64/apibank_tool_14`, is a candidate that stock itself moves by 0.955 without flash attention and by
  0.545 on the CPU. With one slot (no sharing) 0002's scores are bit-identical to requests of one document.
- **CUDA Graph bucketing (0005).** All 12 `test_rerank.py` server tests pass on `0001` to `0005`
  (`results/tests/server-tests-graph.txt`). In the held-out
  A/B (`results/cuda-graph/`), `all` and `graph` both evaluate exactly 550,964 prompt tokens per session, confirming
  that dummy pad tokens are cleared after each decode and excluded from prompt metrics. `top-1` agreement against
  `stock` is 100% at N=1, N=8, and N=32 (`dNDCG@10 = +0.0002` at N=32; N=1 `max|ds| = 0.0041`, `metatool` `0.0000`).
  Capturing 6 distinct buckets adds +14 MiB of GPU VRAM (~2.3 MiB per bucket), and `GGML_CUDA_GRAPH_CACHE_SIZE=4`
  bounds the delta back to +6 MiB via LRU eviction.
- **Other GPUs.** During development the FA translation units compiled without warnings for sm_75, sm_80, sm_89 and
  sm_90; they were not run there. HIP and MUSA compile the same files with `find_masked` always false and were not
  built.

## 7. Limitations and future work

- One GPU (RTX 5080, sm_120) under WSL2 and two model sizes. WSL2 inflates launch overhead and absolute latencies.
  Register pressure differs on other architectures, so the single-sequence costs of 0003 need measuring there.
- Documents share the prefix only if they start in the batch that ends it and fit in it. With small batches
  (`-ub 512`) and long documents few documents share, and documents that start later evaluate the prefix again.
  Keeping the prefix of a request in the cache for its later documents, as a sequence of its own under `-kvu`, would
  let them share too, at the price of cells that must be freed when the request ends.
- The configurations where sharing is off (section 2.1) are excluded by checks in the server and are not covered
  by the tests, except the classifier pooling override, which was checked by hand.
- With a KV cache too small for the slots under overload, stock and the patched server both fail requests with
  "Context size has been exceeded". Those runs recorded aggregate counts. A [paired follow-up on
  4663f9c](../results/prefix-capacity/README.md) tested the standalone prefix patch against stock. At 1,024 KV
  tokens, stock completed 288 of 344 requests and the patch completed all 344.
- 0003 decides from shapes alone whether to search for holes, so every single-sequence prefill ubatch of at least
  256 queries runs a search that finds nothing; long single sequences pay 0.4% to 0.9% in FA kernel time. A hint
  from the graph that the K/V view holds several sequences, as the sparse FA path already receives, and a kernel
  instance without the new call site would remove this cost. The scan also runs once per layer although all layers
  share the mask, as stock's does.
- 0003 covers the MMA path with multi-stage K/V loading only; models without GQA and Turing GPUs run the stock code.
  Ragged per-sequence K/V slices would make the hole search unnecessary on every backend, but need a new layout for
  the FA op.
- The 0004 rule (`n_kv <= 2 * n_q`) comes from three context lengths on one GPU. Stream-k is unbalanced on other
  architectures too; dividing it by visible work would replace the rule.
- 0005 eliminates the CUDA launch and WDDM dispatch bubble on bucketed rerank shapes, cutting 0.6B N=1 P95 by 61.0%
  to 11.3 ms and N=8 `metatool` P95 by 50.9% to 17.0 ms (both below the P95 of vLLM APC-ON's runs from earlier
  sessions, section 4.11). On N=32 `apibank`, the remaining gap against default vLLM (122.5 vs 41.4 ms, also across
  sessions) comes from the benchmark resending each request unchanged in later rounds, where vLLM's prefix cache
  reuses the whole prompt. On cold unseen N=32 `apibank` requests `all` is faster than vLLM (section 4.10). Requests
  that spill past one `-ub 2048` ubatch also evaluate the prefix again (second point of this section). Matching vLLM
  on exact repeats would require keeping each request's whole-prompt KV across requests, which llama.cpp's server
  does not do for rerank tasks.
- Hardware-counter profiling of the FA kernels with Nsight Compute (`scripts/ncu_fa.sh`, `MODE=ncu`) is blocked in
  this WSL2 environment by `ERR_NVGPUCTRPERM` until "Allow access to the GPU performance counter to all users" is
  enabled in the Windows NVIDIA Control Panel and WSL2 is restarted. `MODE=nsys` supplies the per-kernel timing
  breakdown in section 4.10.

## 8. Reproducing the numbers

| Result | Script | Data in this repository |
| --- | --- | --- |
| 4.1 to 4.3 end to end, parts, vLLM | `scripts/ab_holdout.sh` | `results/ab-holdout/` (summaries and pooled raw runs) |
| 4.1 single-document requests | `scripts/ab_holdout.sh` with `SIZES=1 SESSIONS=4 ROUNDS=20` | `results/ab-holdout/n1-only.txt` |
| 4.3 vLLM without prefix caching, 4.5 other configurations | `scripts/ab_holdout.sh` with `VLLM_ARGS`, `SERVER_ARGS` | `results/configs/` |
| 4.4 4B model | `scripts/ab_holdout.sh` with `MODEL` | `results/model-4b/` |
| 4.6 open loop | `scripts/openloop.sh` | `results/openloop/` |
| 4.7 mixed sizes | `scripts/mixed_load.sh` | `results/mixed/` |
| 4.8 FA kernel | `scripts/fa_kernel_ab.sh` | `results/kernel/` |
| 4.9 prefill | `scripts/prefill_bench.sh` | `results/prefill/` |
| 4.10 Nsight 0.6B timeline and FA kernel breakdown | `scripts/nsys_rerank.sh`, `scripts/nsys_analyze.py`, `scripts/ncu_fa.sh` | `results/profile/` |
| 4.11 shape-bucketed CUDA Graph (0005) | `scripts/ab_holdout.sh` | `results/cuda-graph/` |
| 4.12 padding off/on and confirmation | `bash scripts/graph_tail_ab.sh`, `python3 scripts/graph_tail_summary.py` | `results/graph-tail/` |
| 4.13 concurrent mixed load with padding off/on | `bash scripts/graph_mixed_ab.sh`, `python3 scripts/graph_mixed_summary.py` | `results/graph-mixed-load/` |
| 4.14 end-to-end tool selection | `bash scripts/tool_agent_ab.sh`, `python3 scripts/tool_agent_summary.py` | [tool-agent traces and summaries](../results/tool-agent/) |
| Standalone 0001 under KV cache pressure on `4663f9c` | `bash scripts/prefix_capacity_ab.sh`, `python3 scripts/prefix_capacity_summary.py` | [paired requests, server logs and replay instructions](../results/prefix-capacity/) |

`python3 scripts/ab_compare.py results/ab-holdout/runs/stock.jsonl results/ab-holdout/runs/all.jsonl` recomputes
the table in 4.1 from the recorded runs without a GPU.
