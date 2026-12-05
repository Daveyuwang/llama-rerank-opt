# Faster `/v1/rerank` in llama.cpp for causal rerankers: design and measurements

This report covers the six patches in `patches/` and the optional seventh in `patches/optional/`, made against llama.cpp
[b94959a](https://github.com/ggml-org/llama.cpp/commit/b94959a64d011915d77a5381c7d4846dcda99530). Sections 4.1 to 4.9
measure the first four patches (`0001` to `0004`), apart from the CUDA Graph comparisons at the end of section 4.4.
Sections 4.10 to 4.13 add Nsight Systems profiling and the CUDA Graph patches: the multi-key graph cache (`0005`), a fix
to its cache key (`0006`, section 2.6) and the optional rerank shape padding (`0007`). Section 4.14 runs the five-patch
build in a tool-selection agent, and sections 4.15 and 4.16 measure quantized weights and KV caches, power and memory.
All measurements ran on that base, with these patches or with builds of the earlier patch series that section 2 lists,
apart from the stock profile on the development base e4b620a in section 1 and the paired prefix-capacity follow-up on
4663f9c in section 7.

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
| 0001 share the query prefix in a request | `tools/server/server-context.*`, `server-task.h` | +124 | +147 | base |
| 0002 tokenize the query once | `tools/server/server-common.*`, `server-context.cpp` | +65/-1 | +18 | 0001 |
| 0003 skip fully masked K/V blocks | `ggml-cuda/fattn-common.cuh`, `fattn-mma-f16.cuh` | +185/-29 | +111/-6 | base |
| 0004 whole tiles on sm_120 for short K/V | `ggml-cuda/fattn-common.cuh` | +3/-1 | | base |
| 0005 multi-key CUDA Graph cache | `ggml-cuda/{common.cuh,ggml-cuda.cu}` | +94/-22 | +77 | 0002 |
| 0006 graph cache key before allocation, no default cache cap | `ggml-cuda/ggml-cuda.cu` | +8/-4 | +30 | 0005 |
| 0007 (optional) rerank shape padding and its startup guard | `common/common.{h,cpp}`, `tools/server/server-context.cpp` | +166/-3 | +141 | 0006 |

The test lines of 0001, 0002 and 0005 to 0007 are in `tools/server/tests/unit/test_rerank.py`, those of 0003 in
`tests/test-backend-ops.cpp`. The C code of 0005 applies to the base; its tests call `qwen3_reranker()` and `rerank()`
from the tests of 0001 and follow those of 0002. 0005 is meant to be used with 0006, which fixes two defects found after
the first measurements (section 2.6). `scripts/apply_patches.sh` applies 0001 to 0006; 0007 is in `patches/optional/`,
and section 2.7 says when it pays off.

**Builds of the earlier patch series.** Until December 1, one patch 0005 held both the multi-key cache and the padding
with its guard, now 0005 and 0007. The builds `graph`, `graph6` and `graph7` of sections 4.4 and 4.10 to 4.16 therefore
contain the padding and switch it with `LLAMA_RERANK_GRAPH_BUCKETS`. "Five patches" (`graph`) are the four patches plus
the cache and the padding, without 0006; `graph6` adds 0006 before its final revision, with a default cache cap of 64;
`graph7` is 0001 to 0007 as published except for the server tests, which were reorganized for the split, a comment in
0005, and the output flag of the pad tokens in 0007, which only stops a warning that llama logs for every padded decode
(section 2.7). A run of `graph7` with padding off stands for 0001 to 0006. The builds of the published patches are
`split6` (0001 to 0006) and `split7` (0001 to 0007): section 4.12 compares `split6` with `graph7` and runs `split6` and
`split7` on prompts sent once, and section 4.4 quotes the 4B result of those runs. Sections 4.1 to 4.14 were measured
before the runtime guard existed and without 0006, apart from the December 1 runs; the guard does not change the
commands they ran. Sections 4.15 and 4.16, the held-out 4B A/B of section 4.4, the first repeat of section 4.13 and the
capped repeat of section 4.12 used `graph6` (section 4.15 says what changed). The 4B development comparison and the
held-out padding A/B of section 4.4, the uncapped repeat and the held-out padding A/B of section 4.12, and the last
repeat of section 4.13 used `graph7`. Section 6 tests the published patches.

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
models on Ampere or newer, `async_kv_preload` on the host side), one K/V slice, and at least 256 queries when K/V is
read through kv_rows (the default with a unified KV cache) or 1024 without, the stock gate of the scan. Everywhere
else (no GQA, Turing, the vec and tile kernels, decode and small batches, several slices) the scan does only the
stock work and writes zeros. With a threshold of 1024 queries the last, partly filled ubatch of each rerank request
was no longer skipped, and throughput dropped from +63.9% to +58.9% on the dev half; at 256 it recovered and also
covers `-ub 512`.

**Tests.** New test-backend-ops cases put several sequences of unequal length into one K/V slice, optionally with a
shared prefix and with positions before the prefix that no query sees (so that the first visible block is not block
0 and both block orders are used); GQA ratios 2, 4 and 8 plus a set without GQA, which must not skip; K/V lengths of
12k and 20k with 1024 queries, so that the bitmap spans several words (a hole across a word boundary, a fully visible
word); several sequences in one kv_rows list; and long single causal
sequences (4k, 8k, 32k) for performance. Existing case names are unchanged.

### 2.4 Whole tiles on sm_120 when K/V is short (0004)

With whole tiles each CUDA block computes complete output tiles and the hardware schedules them; stream-k instead
splits the work evenly by position before the mask scan cuts off the blocks past `KV_max`. Stock uses whole tiles
for scanned masks only on GB10. On the RTX 5080 whole tiles are faster when the K/V length is close to the query
count (the first ubatches of a prompt, multi-sequence ubatches) and slower on long contexts, where the last wave of
tiles is sparse. 0004 enables whole tiles on `GGML_CUDA_CC_BLACKWELL` when `n_kv <= 2 * n_q`; other GPUs are
unchanged.

### 2.5 Multi-key CUDA Graph cache (0005)

`ggml-cuda` at `b94959a` already supports CUDA Graph capture and replay (splitting ~900 kernels into 512-node chunks),
but keys its `cuda_graphs` map solely on `cgraph->nodes[0]` and requires two consecutive calls with identical node
properties before warmup completes. Because `llama-server` reuses the same compute-graph buffer across requests, any
change in prompt token count overwrites the single entry and triggers `CUDA graph warmup reset`. Under WSL2, falling
back to ~903 direct `cudaLaunchKernel` calls introduces 3.7 to 8.5 ms median dispatch overhead and 20 to 30 ms WDDM
queue spikes on N=1 requests.

0005 keeps one graph per batch shape, with +94/-22 lines in `ggml-cuda` and 77 lines of server tests. It replaces the
single `const void *` key with a 64-bit FNV-1a structural signature over `cgraph->nodes[0]`, `n_nodes`, and each
node's op, type, dimensions, and data pointers (exact `memcmp` verification in `ggml_cuda_graph_update_required`
remains unchanged, so a hash collision cannot cause stale replay). It caps the cache at `GGML_CUDA_GRAPH_CACHE_SIZE`
(default 64; ~2.3 MiB VRAM per captured graph) and extends the idle sweep from 10 s to 60 s so that graphs survive
interleaved N=32 bursts. A batch shape is captured on its second use and replayed from its third, as long as it
recurs in the idle window. At the cap, a new key evicts the least recently used uncaptured entry
(`instances.empty()`), and a captured graph only when no entry is uncaptured. An uncaptured entry is a shape seen
once so far, not necessarily one that never recurs: when captured graphs fill most of the cap and more new shapes
alternate than the remaining entries hold, each of them is evicted before its second use and never captured.
`GGML_CUDA_GRAPH_DEBUG=1` logs every new cache key, every eviction under the cap and the first node field that changed
when a cached graph must be updated; the idle sweep evicts without a log line.

### 2.6 Graph cache key before allocation (0006)

In 0005, `ggml_backend_cuda_graph_optimize` looks up the graph cache while the scheduler is still splitting the
graph, before the tensors are allocated. The structural key includes data pointers, so this key never matches the one
`graph_compute` looks up afterwards, and every batch shape leaves a second cache entry that is never captured. The
extra entries take half the cache, and a shape whose real entry is evicted before its second use is not captured.
0006 replaces the lookup with the check that `ggml_cuda_graph_set_enabled` makes for a new entry (Volta or newer,
graphs not disabled), which creates no entry. Its server test runs with a two-entry cache and also checks that each
batch shape has one key.

0006 also drops 0005's default cap of 64 graphs. A forward pass can need more graphs than that: with `--n-cpu-moe`,
every layer whose experts stay on the CPU starts a new GPU split, and each split has its own graph. A cap below the
number of splits evicts every graph before its second use, so none is ever captured. Without
`GGML_CUDA_GRAPH_CACHE_SIZE`, only the idle sweep evicts, as in stock (after 60 s instead of 10 s); the variable still
sets a cap. The price is memory. Stock keys graphs by their first node and so holds about one per split, while the
structural keys keep one entry per batch shape used in the last 60 s. Over the 10 dev rounds of section 4.12 without
padding that was 116 entries and 91 captured graphs, about 200 MiB of VRAM for the 0.6B model at the 2.3 MiB per graph
of section 4.11. Each entry also holds host memory whether or not it is captured: the node properties that
`ggml_cuda_graph_update_required` compares, 1,056 bytes per graph node, close to 1 MiB per entry for the 0.6B model
(991 nodes). The sweep runs only during graph computes, at most once every 15 s, so while the GPU computes continuously
an entry stays 60 to 75 s after its last use, and longer under sparse traffic; nothing is evicted while the GPU is idle,
and after a pause of 60 s or more the next sweep comes 60 s after work resumes. With the padding of 0007 the same dev
rounds needed 43 entries (`graph6`, none evicted, so its cap did not apply), and three held-out rounds 36 (section 6).

These counts come from requests sent one at a time; the concurrent runs of section 4.13 logged no cache keys. Other
workloads create more keys, and their counts were not measured. Single-stream generation gets a new key each time the
K/V view grows by another 256 cells. Under continuous batching the ubatch shape changes with the number of decoding
slots, so each combination of that number and the K/V widths seen in the last minute keeps an entry. With several GPUs,
where pipeline parallelism is on by default for a layer split with full offload, the scheduler rotates four copies of
the graph inputs each time it rebuilds a graph, and their data pointers are part of the key, so a shape that is rebuilt
(as rerank batches are) can hold up to four entries per split. Stock also destroys a graph executable before
instantiating its replacement, so its graph memory does not grow with the number of shapes; 0005 and 0006 keep an
executable per key until the sweep, or a cap, evicts it, so their graph memory grows with the number of shapes used in
the last minute. A failed `cudaGraphInstantiate` aborts the server (`CUDA_CHECK`, no retry), and so does a failed
allocation in the default VMM memory pool. `--fit` (on by default) projects weights, KV cache and compute buffers but
not captured graphs, the pool or the cuBLAS workspace, so when it sizes the model or context, these must fit in its
margin (1 GiB per device by default, set by `--fit-target`). For generation, several GPUs or concurrent load, set
`GGML_CUDA_GRAPH_CACHE_SIZE` above the number of splits per device (four times that with pipeline parallelism), since a
lower cap evicts each entry before its second use, and low enough that the captured graphs fit in that margin.

In the configuration of section 4.12 (dev queries, 10 rounds, one session per build with debug logging), 0006 cut
the distinct cache keys from 88 to 43 with padding and from 234 to 116 without, and, with the cache capped at 64 in
both builds, raised the CUDA graph captures without padding (the one at startup included) from 32 to 59; without the
cap, 0006 captures 91 (section 6). Captured graphs were never evicted in either build. In a latency A/B of the
recorded five-patch binary against `graph6` (4 sessions, dev, [`results/graph-key/`](../results/graph-key/)), padding on
showed no difference: every P95 interval includes 0 and the scores are identical. With padding off, 0006 cut N=1 P95
from 33.3 to 15.6 ms (95% interval -59.5% to -31.4%) and N=8 MetaTool P95 by 34%, while N=32 P95 rose 3.1% (+1.3% to
+5.4%). The padding-off arms of sections 4.12 and 4.13 ran without 0006. Both sections repeat them with 0006, once
under the cap of 64 (`graph6`) and once without it (`graph7`).

### 2.7 Rerank shape padding (optional 0007)

Without padding, a batch shape that does not recur never gets a graph. 0007 pads rerank batches to a few bucket
sizes, so that requests of different lengths share shapes, with +166/-3 lines and 141 lines of server tests:

- **Causal unified-KV rerank bucket padding (`common.cpp`, `server-context.cpp`).** Reserves one extra `seq_id`
  (`n_parallel`) when unified KV and RANK pooling are enabled (zero extra KV VRAM since `n_stream == 1`). Before
  `decode()`, causal unified-KV rerank sub-batches are padded in `batch.view` up to the next bucket in
  `{128, 192, 256, 384, 512, 768, 1024, 1536, 2048}` with tokens of an extra sequence `pad_seq_id`, which
  `llama_memory_seq_rm(mem, pad_seq_id, -1, -1)` clears right after `decode()`. Because `pad_seq_id` is isolated by the
  causal mask, real slots never attend to pad tokens. The pad tokens are outputs, as llama makes every token of an
  embeddings batch, so RANK pooling also computes a score for `pad_seq_id`, which the server never reads: it takes the
  scores of the slots' sequences. `/metrics` counts only the real sub-batch length. After each padded decode the server
  checks that `pad_seq_id` holds no position. If the padded batch finds no KV slot, the server logs
  `rerank pad: decode failed with K pad tokens, retrying without padding` and decodes the same tokens unpadded (a
  server test reaches this path, section 6). Toggleable with `LLAMA_RERANK_GRAPH_BUCKETS=0`.
- **Runtime guard (`server-context.cpp`).** Padding is meant to let ggml-cuda capture and replay the padded shapes, so
  the server decides once at startup, after the slots exist, and logs `rerank graph buckets: enabled` or
  `disabled (REASON)`. It turns padding off:
  - with `LLAMA_RERANK_GRAPH_BUCKETS=0`;
  - when no CUDA device is registered (Metal, CPU, ROCm and MUSA builds), when the CUDA backend reports no
    `USE_GRAPHS` feature or `GGML_CUDA_DISABLE_GRAPHS` is set, when `--device` selects no CUDA device or a device of
    another backend (an RPC server included), and, without `--device`, when an RPC server is registered;
  - when the model or KV cache is not fully on the GPU: `-ngl` (after `--fit` has chosen it) leaves a layer or the
    output layer on the CPU, `-nkvo` keeps the KV cache in host memory, or `--override-tensor` (also through
    `--cpu-moe`) places tensors elsewhere;
  - when the context cannot isolate a pad sequence: a non-causal model, a KV cache that is not unified, a recurrent
    or hybrid model, a sliding-window KV cache without `--swa-full`, a draft model, or no sequence id left above the
    slots.

  A compile-time `#ifdef GGML_USE_CUDA` would miss most of these cases: the define is also set for ROCm and MUSA
  builds, and it says nothing about offload, device selection or the context. The checks read the configuration
  and not what ggml-cuda does, so a few configurations still pad without captured graphs (section 7).

**Padding also changes kernel choices.** A padded batch has more queries and, from an empty cache, a K/V view as wide as
the bucket rounded up to a multiple of 256 cells instead of the batch rounded up, so it can fall on the other side of
the thresholds of 0003 and 0004. By the launch rules of `fattn-common.cuh`, applied to the padded decodes of the
held-out 0.6B log (a warm-up round and three measured rounds in `results/graph-key/keys-final.tar.gz`,
`scripts/padding_kernel_choices.py`), 0004's choice between stream-k and whole tiles switches on 6 of 10 N=8 MetaTool
queries (5 to whole tiles, 1 to stream-k), 2 of 10 N=8 APIBank queries and 2 of 10 N=32 MetaTool queries. N=32 APIBank
prompts span several batches, so their padded last batch does not start from an empty cache, and they were not counted.
On 4 of 10 N=1 APIBank queries padding crosses 0003's 256-query threshold, which changes only the scan kernel, since a
mask 256 columns wide holds one K/V block. N=1 MetaTool crosses neither threshold, though on 3 of 10 queries the
stream-k grid, and with it the fixup kernel, changes. For the 4B model, assuming the same 168 resident blocks, the tile
choice switches on 9 of 10 held-out N=1 APIBank queries, 1 of 10 N=1 MetaTool queries and 6 of 10 N=8 MetaTool queries,
and on no N=8 APIBank or N=32 MetaTool query. For the 0.6B model the matmuls change too: a padded N=8 batch pools 9
sequences instead of 8 (the pad sequence included), which moves the score head from the MMVQ to the MMQ kernel, and 22
of the 67 distinct padded sizes in the log, such as 558 to 768 and 1377 to 1536, change the MMQ schedule or the fused
FFN gate. The padded-against-unpadded differences of sections 4.4 and 4.11 to 4.13 therefore include these kernel
changes besides graph replay and pad compute. Of the 0.6B comparisons, held-out N=1 (the 19% below) and dev N=1 MetaTool
(sizes from tokenizing the dev prompts, since the dev logs record none) cross no 0003 or 0004 decision other than the
scan, though the stream-k grid and the MMQ tile width still change on some queries. The requests sent once were not
checked, and section 4.13 logged no batch sizes. At 2,048 queries Nsight Compute measured whole tiles about 35 us per
layer faster than stream-k with its fixup for nine sequences and 89 us faster for one sequence (section 4.10); no
profile covers the sizes that switch, so the size of the effect here is unknown. A control with padding on and graphs
off would isolate graph replay, though not separate the kernel changes from pad compute, and it needs a code change: the
guard turns padding off when `GGML_CUDA_DISABLE_GRAPHS` is set, and `GGML_CUDA_POOL_DEBUG`, which disables graphs
without the guard noticing, replaces the memory pool, which spoils timing.

**When 0007 pays off.** For single-document requests sent one at a time to the 0.6B model, padding cut the
held-out N=1 P95 by a further 19% against 0001 to 0006 when the requests repeat, and by 25%, with 3% more throughput,
when every prompt is new (section 4.12). Where batches are long or the model is larger it costs throughput: about 2% at
N=8 and 32 with the 0.6B model (section 4.12), 8% and 5% with the 4B model (section 4.4), and 7% for new
single-document prompts with the 4B model (section 4.12). Under concurrent mixed load it raised the pooled P95 at all
four load points (section 4.13). The series therefore stops at 0006, and 0007 suits deployments that send mostly
single documents to a small model.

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

**Kernels.** `test-backend-ops perf` on FA shapes of Qwen3-0.6B (head dim 128, 16 Q heads, 8 KV heads); each case runs
all builds back to back with the order rotated every repetition. Whole-model prefill uses `llama-bench` with the same
rotation. The RTX 5080 runs long kernels close to its power limit (360 W) at about 2.7 GHz, single samples swing by
about 5%, and with 6 repetitions differences below 2% cannot be resolved. These two measurements ran with an earlier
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

![RTX 5080 N=32 P95 latency, Apple M5 Metal N=32 throughput gain, and RTX 5080 N=1 CUDA Graph P95](figures/cross-platform-rerank.png)

*The top panel shows RTX 5080 P95 latency at N=32, with throughput gain over stock in parentheses (sections 4.1 to 4.4).
At lower left, M5 throughput gains for `0001` and `0002` appear beside the bars, with P95 changes in parentheses
(section 4.17). At lower right, the N=1 comparison uses `0001` to `0004` (Base), `0001` to `0006` (Cache) and
`0001` to `0007` (Padded). The repeated-query runs use `graph7` with padding off or on. The single-pass run uses `split6` and
`split7` after a warm-up on separate queries (sections 4.4 and 4.12).*
[Figure script](../scripts/make_figures.py)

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

**With the CUDA Graph patches.** A held-out A/B of the four patches against `graph6` (0001 to 0006 with the padding of
0007 on; 2 sessions of 5 rounds, same 4B file) shows that these patches help the 4B model only at N=1. Over both
domains, N=1 P95 fell 14.7% (35.2 to 30.0 ms, interval -17.8% to -13.1%) and throughput rose 14.2%, while P95 rose 3.5%
at N=8 and 3.1% at N=32 and throughput fell 5.4% and 3.4%. MetaTool and APIBank requests have separate latency ranges at
N=8 and 32, so the table splits them:

| N | Scope | Four patches P50 / P95 (ms) | `graph6` P50 / P95 (ms) | P95 change (95% CI) | Throughput |
| --- | --- | ---: | ---: | --- | ---: |
| 1 | all | 25.2 / 35.2 | 21.2 / 30.0 | -14.7% (-17.8%, -13.1%) | +14.2% |
| 8 | metatool | 36.3 / 44.2 | 36.7 / 52.5 | +18.8% (-5.4%, +22.0%) | -0.8% |
| 8 | apibank | 107.7 / 126.2 | 128.8 / 130.4 | +3.3% (+2.9%, +5.6%) | -6.9% |
| 32 | metatool | 96.1 / 113.9 | 105.6 / 136.1 | +19.5% (0.0%, +21.0%) | -9.6% |
| 32 | apibank | 478.2 / 509.6 | 495.5 / 525.7 | +3.2% (+0.7%, +3.8%) | -2.0% |

Both builds evaluate the same 550,964 prompt tokens per session, and the top-1 document agrees on every request.
[A/B summary and runs](../results/cuda-graph-4b/)

**The padding costs the 4B model time.** The development comparison of section 4.12 with the 4B model (six sessions;
four patches against `graph7` with padding off and on, no cache cap) separates the cache from the padding.
Without padding, 0001 to 0006 matched or beat the four patches at every size: N=1 P95 -7.1% (interval -31.8% to -3.2%)
with 18.0% more throughput, N=8 P95 -2.6%, N=32 P95 +0.4%. Turning padding on cost throughput at N=8 (-5.6%) and N=32
(-3.6%; MetaTool -13.0%, its P95 +13.0%, interval +9.3% to +16.4%) and gained nothing at N=1 (P95 +5.4%, interval -3.0%
to +17.7%). At N=8 and 32 a 4B forward pass is long enough that the launch overhead that graph replay removes matters
little (+1.8% and +0.3% throughput without padding), while each pad token costs as much as a real one; at N=1, where
replay helps, the cache without padding already captures the batch shapes that repeat. Padding also changes kernels: on
the held-out sizes it switches the 4B FA tile choice on 9 of 10 N=1 APIBank queries and 6 of 10 N=8 MetaTool queries,
and on none at N=8 APIBank or N=32 MetaTool (section 2.7).
[Development comparison](../results/graph-tail/dev-4b-0006.json)

A held-out A/B confirmed it (`ab_holdout.sh`, 3 sessions of 5 rounds with the three servers in rotated order; `graph7`
without a cache cap, padding off through `LLAMA_RERANK_GRAPH_BUCKETS=0` in a wrapper). Against the four patches, padding
off cut N=1 P95 by 5.5% (interval -11.6% to -0.3%) with 12.2% more throughput and stayed within 2.4% of their P95 at N=8
and 32. Turning padding on raised the P95 by 9.6% at N=8 (+4.1% to +19.5%) and 3.1% at N=32 (+0.6% to +5.8%), cut
throughput by 7.9% and 4.7%, and changed N=1 P95 by +5.0% (-0.8% to +13.0%). With the 4B model, 0001 to 0006 without
0007 is the better build. With prompts that do not repeat (section 4.12), 0001 to 0006 also cut the N=1 P95 by 5.4%
against four patches (-10.5% to +0.3%), while 0007 raised it by 3.0% (+0.1% to +6.5%) and cost 6.8% of throughput.
[Held-out comparisons](../results/padding-holdout/) · [Requests sent once](../results/patch-split/)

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

Multi-sequence ubatches gain mostly from 0003; single causal sequences whose K/V length is at most twice the query count
gain from 0004. Both multi-sequence cases also meet 0004's condition, so their change includes whole tiles, and this A/B
has no build with 0003 alone. In the Nsight Compute profile of section 4.10, which flushes L2 before every kernel and so
gives other times than this table, 0003 alone cut the FA time of the 2304 x 2048 case by 44.4% (363.1 to 201.9 us) and
0003 with 0004 by 54.3% (to 166.1 us). Longer single sequences, which neither patch speeds up, show the cost of 0003's
search: +0.4% to +0.9%. During development, 24 rotated repetitions with builds that each contained half of 0003
attributed about a quarter of this cost to the longer scan and the rest to the call site; those runs are not archived.
`ptxas -v` reports the same registers and spills for the kernel as stock (255 registers, 76 bytes of spill stores, 180
bytes of spill loads) and the PTX main loop is unchanged, so the call-site share most likely comes from instruction
scheduling or code layout.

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
| llama.cpp `all`, fixed 189 tok | 7.17 | 7.53 | 5.48 | 0.58 | 1.78 | 903 (2 graph launches) | 100% |
| llama.cpp `all`, alternating 102/207 tok | 10.70 | 27.47 | 5.07 | 8.79 | 1.43 | 903 (903 direct) | 0% |
| llama.cpp `all`, dev `metatool` (101 to 147 tok) | 10.28 | 16.41 | 4.53 | 4.06 | 1.60 | 903 (903 direct) | 0% |
| llama.cpp `all`, dev `apibank` (219 to 260 tok) | 11.69 | 13.90 | 6.21 | 7.20 | 1.54 | 903 (903 direct) | 0% |
| llama.cpp five patches (`graph`), dev `metatool` (bucketed) | 7.1 (holdout) | 10.2 (holdout) | 4.92 | 0.61 | 1.24 | 903 (2 graph launches) | 100% |
| llama.cpp five patches (`graph`), dev `apibank` (bucketed) | 10.1 (holdout) | 12.0 (holdout) | 6.21 | 0.75 | 1.61 | 903 (2 graph launches) | 100% |
| vLLM APC-OFF + PIECEWISE Graph, fixed 189 tok | 6.22 | 15.25 | 2.49 | 0.90 | 3.32 | 281 | 100% |
| vLLM APC-OFF + PIECEWISE Graph, dev `metatool` | 9.51 | 14.52 | 2.37 | 1.93 | 3.75 | 281 | 100% |
| vLLM APC-OFF + PIECEWISE Graph, dev `apibank` | 9.18 | 13.35 | 3.48 | 2.21 | 3.99 | 253 | 100% |
| vLLM APC-OFF + `--enforce-eager`, fixed 189 tok | 11.08 | 27.05 | | | | eager | 0% |
| vLLM APC-ON + PIECEWISE Graph, fixed 189 tok | 5.60 | 10.27 | 1.89 | 0.81 | 3.51 | 281 | 100% |

Each no-profiler row holds 5 to 8 requests (the fixed-shape rows: the 6 after two warm-up requests), so its
nearest-rank P95 is its slowest request. The two five-patch rows come from the second pass of a later trace of the
five-patch build (`results/profile/nsys_llama_p2_buckets.txt`); their wall-clock columns are the held-out P50 and P95 of
section 4.11.

In the vLLM traces a single-document request leaves one GPU burst, but the seven N=32 requests leave 2 (APC off) or 8
(APC on), so the bursts cannot be paired with the requests by count. The vLLM `nsys` columns come from
`nsys_analyze.py --gap-ms 12.0 --min-kernels 20` (the options of `nsys_rerank.sh` for vLLM) with `--skip 12` (APC off)
and `--skip 13` (APC on). The per-request records pair all 28 single-document requests in each trace after dropping
startup bursts. Each record set ends with one aggregate for the seven N=32 requests.
[APC off](../results/profile/nsys_vllm_apc_off_graph.nsys.txt) · [APC on](../results/profile/nsys_vllm_apc_on_graph.nsys.txt)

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
- **FA per-kernel times during CUDA Graph replay.** Nsight Systems traced individual graph nodes in
  `test-backend-ops perf` on the RTX 5080. Each row sums the median durations of the scan, attention and fixup
  kernels after discarding the first five launches of each kernel. The launch count includes those first five and
  applies to each kernel present. Both binaries match those used for the stock and combined FA hardware counters
  below. Section 4.8 gives the rotated timing comparison.
  [Run settings and summary](../results/profile/fa_nsys_breakdown.txt) · [Per-launch timings](../results/profile/fa_nsys_launches.tsv.gz)

| Shape | Build | `mask_to_KV_max` (us) | `flash_attn_ext_f16` (us) | `stream_k_fixup` (us) | Sum (us) | Launches per kernel |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `kv=2304, nb=2048, seqs=9, prefix=96` | stock | 5.06 | 321.58 | 12.42 | 339.05 | 2,731 |
| `kv=2304, nb=2048, seqs=9, prefix=96` | all | 7.36 | 125.03 | absent | 132.39 (-61.0%) | 6,499 |
| `kv=2048, nb=2048, seqs=1, prefix=0` | stock | 4.29 | 287.78 | 12.42 | 304.49 | 3,007 |
| `kv=2048, nb=2048, seqs=1, prefix=0` | all | 4.58 | 216.73 | absent | 221.30 (-27.3%) | 4,069 |
| `kv=8192, nb=2048, seqs=1, prefix=0` | stock | 7.14 | 1088.45 | 13.19 | 1108.77 | 838 |
| `kv=8192, nb=2048, seqs=1, prefix=0` | all | 10.98 | 1096.32 | 13.22 | 1120.51 (+1.1%) | 831 |

  At `kv=8192`, the scan took 3.84 us longer and the main kernel 7.87 us longer than stock.
  Over the rotated repetitions of section 4.8 the FA time at 8192 x 2048 changed by
  +0.8% [+0.0, +1.7].
- **FA hardware-counter attribution (`results/profile/fa_ncu_summary.txt`, `MODE=ncu scripts/ncu_fa.sh`).** Nsight
  Compute 2026.4.0 (`--clock-control none --replay-mode kernel --cache-control all --launch-skip 3 --launch-count 9`,
  graph node profiling enabled) profiled `stock` (`b94959a` + 0003 test cases), `0003` alone (`b94959a` + 0003), and
  `all` (`0003 + 0004`, using the `graph6` build whose FA CUDA headers match the published 0003 and 0004 patches
  byte-for-byte; all three compiled with GCC 14.4, CUDA 13.0 and `120a-real` in Release mode). Values are medians over
  2 to 5 steady-state launches per kernel. `L2` is `lts__t_bytes.sum` (1 MB = 10^6 bytes), `TEX L2 miss` is
  `lts__t_sectors_srcunit_tex_lookup_miss.sum * 32`, `DRAM` is `dram__bytes.sum`, `SM%` is
  `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `TC cyc / inst` are
  `sm__pipe_tensor_cycles_active` and `sm__inst_executed_pipe_tensor` (% of peak active), `Occ%` is
  `sm__warps_active.avg.pct_of_peak_sustained_active`, `SM bal` is `sm__cycles_active.avg / max`, and stalls are
  `smsp__average_warps_issue_stalled_*_per_issue_active.ratio` (warps stalled per active issue cycle):

  **Main FA kernel (`flash_attn_ext_f16`, 255 regs/thread, 38,400 B shared mem/block, register limit 2 blocks/SM = 16.7% theoretical occupancy in all builds):**

| Shape | Build | Grid | Time (us) | DRAM (MB) | L2 (MB) | TEX L2 miss (MB) | L2 hit | SM% | TC cyc / inst | Occ% | SM bal | Warp inst (M) | Stalls: `long_sb` / `wait` / `math` / `bar` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `kv=2304, seqs=9, pre=96` | stock | 168 | 339.26 | 33.81 | 497.65 | 55.64 | 88.6% | 43.2% | 66.6% / 44.6% | 15.4% | 65.4% | 51.78 | 1.58 / 1.77 / 2.03 / 0.17 |
| `kv=2304, seqs=9, pre=96` | 0003 | 168 | 172.54 | 39.57 | 270.30 | 52.66 | 80.0% | 41.7% | 53.1% / 35.3% | 15.8% | 79.7% | 28.56 | 2.78 / 1.79 / 1.71 / 0.17 |
| `kv=2304, seqs=9, pre=96` | all | 512 | 151.90 | 45.77 | 259.33 | 47.22 | 80.9% | 47.3% | 56.4% / 37.5% | 15.8% | 89.1% | 27.27 | 2.53 / 1.81 / 1.74 / 0.19 |
| `kv=2048, seqs=1, pre=0` | stock | 168 | 308.38 | 42.71 | 417.27 | 53.53 | 87.0% | 39.1% | 63.5% / 42.4% | 15.6% | 62.1% | 43.57 | 1.82 / 1.78 / 1.96 / 0.17 |
| `kv=2048, seqs=1, pre=0` | 0003 | 168 | 312.32 | 49.97 | 418.01 | 53.54 | 86.8% | 38.5% | 62.8% / 42.0% | 15.6% | 62.2% | 43.56 | 1.89 / 1.78 / 1.97 / 0.18 |
| `kv=2048, seqs=1, pre=0` | all | 512 | 238.82 | 39.94 | 410.06 | 48.12 | 87.5% | 51.2% | 66.0% / 43.9% | 15.4% | 78.8% | 42.49 | 1.75 / 1.80 / 1.92 / 0.17 |
| `kv=8192, seqs=1, pre=0` | stock | 168 | 1091.15 | 163.32 | 2345.56 | 162.79 | 93.0% | 70.2% | 79.1% / 53.3% | 14.9% | 89.1% | 240.50 | 0.59 / 1.74 / 2.42 / 0.15 |
| `kv=8192, seqs=1, pre=0` | 0003 | 168 | 1102.18 | 170.16 | 2352.93 | 154.18 | 93.0% | 69.4% | 78.5% / 53.0% | 15.0% | 88.6% | 240.10 | 0.61 / 1.75 / 2.44 / 0.16 |
| `kv=8192, seqs=1, pre=0` | all | 168 | 1095.60 | 123.49 | 2347.32 | 114.99 | 94.8% | 69.7% | 78.6% / 53.0% | 15.0% | 88.8% | 240.10 | 0.62 / 1.75 / 2.44 / 0.16 |

  **Scan (`flash_attn_mask_to_KV_max`, grid 64) and stream-k fixup (`flash_attn_stream_k_fixup_general`, grid 10,752, 38 regs, 84% to 89% occupancy):**
  - On `kv=2304, seqs=9, pre=96`, 0003 alone cuts `main` L2 traffic by 45.7% (497.65 to 270.30 MB) and executed warp
    instructions by 44.8% (51.78M to 28.56M), while raising SM load balance from 65.4% to 79.7%. Removing redundant
    masked K/V re-reads that hit in L2 (and dropping rotation on tiles with holes) lowers the L2 hit rate from 88.6% to
    80.0%, shifts `long_scoreboard` stall up from 1.58 to 2.78 warps/issue, and lowers active Tensor Pipe duty cycle
    from 66.6% to 53.1% because fixed prologue and cold-Q loads amortize over fewer K/V iterations; total kernel work
    still falls by nearly half. Adding 0004 (`all`) switches `grid` from 168 to 512, eliminates `fixup` (saving
    14.62 us, 16.44 MB L2, 10.65 MB TEX L2 miss, 10.87 MB DRAM and 8.60M warp instructions), cuts `main` TEX L2 misses
    by another 5.44 MB (no `dst_meta` fixup buffer writes), raises SM balance to 89.1% and SM throughput from 41.7% to
    47.3%, and lowers `long_scoreboard` stall to 2.53. Over `scan + main + fixup`, `all` cuts total L2 traffic by
    48.3% (518.98 to 268.50 MB) and TEX L2 miss bytes by 21.1% (71.01 to 56.01 MB).
  - On `kv=2048, seqs=1, pre=0`, 0003 alone leaves `main` unchanged (L2 417.27 vs 418.01 MB, TEX L2 miss 53.53 vs
    53.54 MB, warp instructions 43.57M vs 43.56M, SM balance 62.1% vs 62.2%), isolating 0004. Whole tiles (`all`) raise
    SM balance from 62.1% to 78.8%, directly verifying the stream-k imbalance model in section 5 (mean 110 / max 196 =
    56.1% block balance). Elapsed SM throughput rises from 39.1% to 51.2% (+31% relative), active Tensor Pipe cycles
    rise from 63.5% to 66.0%, `fixup` disappears (saving 15.81 us, 16.52 MB L2, 10.65 MB TEX L2 miss and 8.60M
    instructions), and `main` TEX L2 misses drop by 5.41 MB (53.53 to 48.12 MB). Achieved occupancy stays at the same
    register-limited ceiling (15.4% to 15.8% against 16.7% theoretical at 255 regs/thread).
  - On `kv=8192, seqs=1, pre=0`, `stock`, `0003` and `all` launch the same stream-k grid (168) with identical
    registers (255), shared memory (38,400 B), achieved occupancy (14.9% to 15.0%), SM balance (88.6% to 89.1%), and
    total L2 volume (2,345.6 to 2,352.9 MB). Both patched builds execute 0.17% fewer warp instructions than stock
    (240.10M vs 240.50M), yet SM throughput dips 0.5 to 0.8 percentage points (70.2% to 69.4% and 69.7%), active Tensor
    Pipe cycles dip 0.5 to 0.6 points (79.1% to 78.5% and 78.6%), and `long_scoreboard`, `wait`, `barrier`, `math` and
    `mio` stalls each increase by 0.01 to 0.02 warps/issue. That confirms section 4.8: the main-kernel share of the
    +0.8% cost comes from slightly lower issue efficiency around the added call-site logic rather than register spills,
    occupancy loss, or extra L2 traffic. The scan kernel adds the remaining cost (8.88 to 11.87 and 12.05 us at
    `kv=8192`, and 9.25 to 14.21 and 14.75 us at `kv=2304`), as registers rise from 48 to 56, shared memory from 1,152
    to 1,280 B, L2 reads from 4.91 to 6.13 and 6.31 MB (4.85 to 9.04 and 9.17 MB at `kv=2304`), warp instructions from
    0.29M to 0.47M (0.58M at `kv=2304`), and `barrier` stall from 0.14 to 1.00 and 1.02 (0.15 to 2.26 and 2.29 at
    `kv=2304`) from the added `__syncthreads()` bitmap passes.
  - Note on `dram__bytes.sum` under `--cache-control all`: NCU flushes the RTX 5080's 64 MB L2 cache before every
    kernel replay, so cold reads of `Q`, `K`, `V`, `mask` and `dst` (~50 to 53 MB for `kv=2048/2304`) hit DRAM on every
    build regardless of K/V reuse, and `dram__bytes.sum` is a device-wide counter that varies by 10 to 20 MB between
    launches on a shared Windows WDDM desktop GPU (and at `kv=8192`, where the ~101 MB working set exceeds L2, capacity
    misses also shift between 115 and 163 MB between runs). The kernel's own memory work is therefore read from
    `lts__t_bytes.sum` and `lts__t_sectors_srcunit_tex_lookup_miss.sum`, which stay repeatable to 0.1% on the in-L2
    shapes. [NCU summary](../results/profile/fa_ncu_summary.txt) ·
    [Raw CSVs and settings](../results/profile/fa_ncu_csvs.tar.gz)

### 4.11 Shape-bucketed CUDA Graph replay (five patches)

Frozen held-out A/B comparing `all` (0001 to 0004) against `graph` (five patches: the cache and the padding, before
0006) in the same rotated sessions (2 sessions of 5 rounds, profiler off, `results/cuda-graph/ab-all-graph.json`), plus
cross-checks against the `stock` and `vLLM` (APC ON) held-out runs recorded in the earlier sessions of sections 4.1 and
4.3 (`results/cuda-graph/cross-compare.txt`):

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
  session; all 12 server tests of 0001 and 0002 pass; `top-1` agreement against `stock` is 100% at N=1, N=8, and N=32
  (`dNDCG@10 = +0.0002` at N=32; N=1 `max|ds| = 0.0041`, `metatool` `0.0000`). Capturing 6 distinct buckets adds +14 MiB
  of GPU VRAM (~2.3 MiB per bucket), and eviction under `GGML_CUDA_GRAPH_CACHE_SIZE=4` (uncaptured entries first, then
  the least recently used) bounds the delta back to +6 MiB.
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

Padding changed the top result on one of the 20 development queries at N=8. For `apibank_query_24`, A and B ranked tool
33 (0.01571) just above the labeled tool 23 (0.01538). C placed tool 23 first (0.01761) in all 60 repetitions. At N=32
every development query retained the same top result. [Development requests](../results/graph-tail/dev.tar.gz)

**The first run kept padding on by default** (before 0006; the repeats below narrow the effect, and the padding is now
the optional 0007). On holdout, APIBank N=8 P95 fell 6.0% (95% interval, 4.0% to 7.7% lower), while the median rose from
28.0 to 29.6 ms. Each server completed 400 such requests with zero over 100 ms. The four session P95s were 33.1, 32.6,
32.5 and 32.4 ms for A, and 30.6, 30.5, 30.8 and 30.7 ms for C. Single-document P95 fell 69.2%. Both results met the
preselected thresholds of at most a 10% APIBank P95 increase at the upper confidence bound and at least a 30%
single-document P95 reduction. The slower APIBank tail in section 4.11 did not recur, so its cause remains unresolved.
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

All 4,800 holdout requests returned one valid score per candidate. At N=8, top-1 agreed on 800/800 requests and mean
nDCG@10 moved from 0.9006 to 0.8992. At N=32, top-1 agreed on 796/800 and mean nDCG@10 rose from 0.7564 to 0.7582. All
four disagreements were on `metatool_which_query_142`, the same pair of tools seen in section 4.11. On the five request
orders shared with that campaign, all 1,200 five-patch score vectors exactly matched an earlier record for the same
query, size and order. The five additional orders produced two previously unseen N=32 query-level nDCG values. In both
cases A and C agreed at the affected round. [Raw holdout runs and settings](../results/graph-tail/holdout.tar.gz)

**Repeat with 0006.** On December 1 the development comparison ran twice more with 0006 in B and C: once with
`graph6` and the cache capped at 64, as in the first run, and once with `graph7` and no cap, the default of 0006.
Four patches gave the same N=1 P95 as on November 25 (32.6 ms in both repeats against 32.3 ms). The run without a cap
measures the published patches: padding off is 0001 to 0006, and padding on adds 0007:

| Candidates | Dev queries | Four patches P95 (ms) | 0001 to 0006 P95 (ms) | with 0007 P95 (ms) | 0007 against 0001 to 0006: P95 (95% CI) | Throughput |
| ---: | --- | ---: | ---: | ---: | --- | ---: |
| 1 | MetaTool | 31.4 | 11.8 | 7.4 | -37.0% (-39.6%, -35.0%) | +0.4% |
| 1 | APIBank | 33.4 | 12.6 | 11.2 | -11.4% (-20.5%, +11.3%) | -3.9% |
| 8 | MetaTool | 36.4 | 16.4 | 13.3 | -18.9% (-23.5%, -16.4%) | +1.3% |
| 8 | APIBank | 44.1 | 38.0 | 39.1 | +3.0% (-6.2%, +3.2%) | -4.0% |
| 32 | MetaTool | 41.3 | 31.9 | 29.9 | -6.2% (-9.5%, -0.9%) | -3.6% |
| 32 | APIBank | 130.3 | 128.2 | 127.1 | -0.9% (-2.9%, -0.3%) | +0.7% |

0006 changes what the padding is for. With the key fixed, padding off captures the batch shapes that repeat: over both
domains it cut N=1 P95 by 62.7% against four patches (32.6 to 12.2 ms), close to the 67.2% with padding on, and doubled
N=1 throughput (+110%). Padding on still shortens the tail at N=1 (-12.1% over both domains, interval -25.5% to -5.9%)
and at N=8 MetaTool, but not at N=8 APIBank, where the first run found its main effect: there P95 was higher with
padding in all six sessions (39.0 to 39.4 ms against 37.8 to 38.3 ms), and throughput fell 4.0%. With the cap of 64,
padding off lost graphs to evictions (section 6) and measured an N=1 P95 of 15.5 ms instead of 12.2, which made padding
look stronger (-29.1% at N=1). On these repeated requests, padding therefore remains a tail optimization for the 0.6B
model, at up to 4% of throughput (APIBank at N=1 and 8, MetaTool at N=32); with the 4B model it costs more than it saves
(section 4.4). Padding changed the top result of `apibank_query_24` at N=8, as in the first run. Besides graph replay
and pad compute, padding changes kernels: on the held-out sizes it switches the FA tile choice on 6 of 10 N=8
MetaTool queries, it moves the score-head matmul of every N=8 request that fits in one 2,048-token batch from MMVQ to
MMQ, and N=1 MetaTool crosses no 0003 or 0004 decision on dev either (section 2.7). [Comparison without a
cap](../results/graph-tail/dev-0006-nocap.json) · [with a cap of 64](../results/graph-tail/dev-0006.json)

A held-out A/B of `graph7` without a cache cap (3 sessions of 5 rounds, four patches, padding off and padding on
in rotated order, as for the 4B model in section 4.4) confirms this. Against four patches, padding off cut
N=1 P95 by 49.7% (28.5 to 14.3 ms, interval -53.4% to -46.8%) and raised N=1 throughput by 66.2% and N=8 throughput by
11.2%. Padding on cut N=1 P95 by another 18.7% (to 11.7 ms, interval -21.6% to -14.9%) at the same N=1 throughput
(-0.5%), and cost 1.9% of throughput at N=8 and 2.2% at N=32, where its P95 was 1.6% higher (+0.5% to +2.9%).
[Held-out comparisons](../results/padding-holdout/)

**The published 0001 to 0006.** Two held-out A/Bs check that `graph7` with padding off stands for a build of the
published 0001 to 0006 (`split6`). Both returned identical scores for every request. In a three-way run with the four
patches (3 sessions of 5 rounds), `split6` cut N=1 P95 by 56.4% against four patches (27.0 to 11.8 ms, interval
-59.1% to -54.5%) with 81.5% more N=1 throughput, and its P95 was within 0.4% of `graph7` with padding off at every
size, each interval including 0. A repeat with only these two builds (4 sessions) gave the same: P95 0.0% at N=1
(-2.6% to +2.8%), -0.4% at N=8 and +0.1% at N=32, throughput within 0.7%. Both builds ran faster in these sessions
than in the A/B above (padding off: N=1 P95 11.8 against 14.3 ms), so only comparisons in the same run count.
[Held-out A/Bs](../results/patch-split/)

**Prompts that do not repeat.** In all the A/Bs above, each round resends the requests of the round before, so
every batch shape recurs and the cache captures it without padding. A last A/B sends each of the 32 candidates of
every held-out query once, as its own N=1 request: 640 prompts per session, after a warm-up round that sends the dev
queries the same way (`rerank_bench.py --each-candidate` with `WARMUP_PARTITION=dev`; four patches, `split6` and
`split7`, 3 sessions). Prompt lengths still coincide by chance, and 0001 to 0006 cut N=1 P95 by 49.6% against four
patches (28.4 to 14.3 ms) with 86.1% more throughput. 0007 cut it by another 25.1% (to 10.7 ms, interval -30.2% to
-16.3%) and raised throughput by 2.7%, in each session (P95 13.3 to 14.9 ms without padding, 10.6 to 10.8 ms with
it); the gain came from APIBank (-28.9%), while MetaTool's -6.3% is within its interval. Padding moved scores by up to
0.46 in logit space, less than batching moves single candidates in stock (section 3). With the 4B model, 0001 to 0006
cut the N=1 P95 of these requests by 5.4% against four patches (-10.5% to +0.3%) with 15.3% more throughput, and 0007
raised it by 3.0% (+0.1% to +6.5%) and cost 6.8% of throughput. Requests of 8 and 32 documents were not measured this
way. [Requests sent once](../results/patch-split/)

### 4.13 CUDA Graph padding under concurrent mixed load

The 0.6B server received two independent Poisson request streams on the RTX 5080. The large stream sent 32 documents per
request at a nominal 2 requests/s. The small stream sent eight documents per request at 30 or 40 requests/s. Each of
three sessions used a different arrival seed and measured each build for 75 s per rate. A single client clock scheduled
both streams, with the same arrival times, queries and candidate lists for every build in a session. The three server
orders were ABC, BCA and CAB, using the configurations from section 4.12. Each server restarted between configurations.
Each load point followed an eight-second mixed warm-up and ran until all responses returned. [Benchmark
runner](../scripts/graph_mixed_ab.sh) · [Load generator](../scripts/graph_mixed_load.py)

Latency starts at the scheduled arrival and ends after the client checks that every candidate has one finite
score in range. P95 uses successful requests. Completion rate divides their count by the shared observation window
for both streams, including time spent draining queued requests after the 75-second arrival period.

**Padding does not help under concurrent load.** In this first run at 40/s, padding raised the large-request P95 in all
three sessions, by 2.2%, 6.4% and 1.4% (pooled 889 to 924 ms, +4.0%), and lowered the small-request P95 from 233 to 230
ms (-1.3%). The complete five-patch build at its default improved P95 over the four-patch baseline in all four
comparisons below. At the lighter load, the direction of the same-binary padding effect varied by session. Two repeats
with 0006 follow: with the cache capped at 64 the sign of the padding effect changed from session to session, and with
`graph7` and no cap, padding raised the pooled P95 at all four load points. For concurrent traffic, 0001 to 0006 without
0007 is the better build. [Pooled and per-session results](../results/graph-mixed-load/summary.json)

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

**Repeat with 0006.** On December 1 the three sessions ran again with the same arrival schedules and `graph6` (0001 to
0006 with the padding of 0007 switchable, before the final revision; cache cap 64 as before) in place of the five-patch
build. All 49,335 measured requests completed without failures. Every configuration was slower than in the first run
(four patches: P95 10% to 34% higher), so only the comparisons in this run count.

| N=8 arrivals/s | Documents per request | Four patches P50 / P95 (ms) | `graph6`, padding off P50 / P95 (ms) | `graph6`, padding on P50 / P95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 8 | 43 / 172 | 36 / 151 | 38 / 154 |
| 30 | 32 | 152 / 523 | 137 / 493 | 140 / 485 |
| 40 | 8 | 83 / 374 | 63 / 281 | 62 / 288 |
| 40 | 32 | 232 / 1,121 | 202 / 1,028 | 206 / 952 |

At 40/s, turning padding on changed the 32-document P95 by -5.0%, -3.6% and +6.8% in the three sessions, and the
8-document P95 by -0.2%, -9.0% and +10.5%; at 30/s the changes ranged from -8.7% to +14.9%. The sign changes from
session to session, and session and order coincide here: only the third session ran padding on before padding off,
and it is the only one where padding lost at every point, while in the other two the arm that ran second was faster
at 7 of 8 points. Three sessions cannot separate this from a position effect; the first run showed no such pattern.
Pooled, both settings beat four patches at both loads and sizes; in the third session at
30/s the 32-document P95 with padding (472 ms) was above four patches (445 ms).
[Pooled and per-session results](../results/graph-mixed-load/summary-0006.json) ·
[Raw requests and settings](../results/graph-mixed-load/runs-0006.tar.gz)

**Repeat with `graph7`.** The same schedules ran a third time with `graph7` and no cache cap, so that padding off is
0001 to 0006 and padding on adds 0007. All 49,335 measured requests completed without failures.

| N=8 arrivals/s | Documents per request | Four patches P50 / P95 (ms) | 0001 to 0006 P50 / P95 (ms) | with 0007 P50 / P95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 8 | 42 / 168 | 35 / 144 | 37 / 161 |
| 30 | 32 | 152 / 509 | 137 / 471 | 142 / 490 |
| 40 | 8 | 71 / 332 | 63 / 313 | 75 / 508 |
| 40 | 32 | 222 / 1,089 | 214 / 1,030 | 242 / 1,069 |

Padding raised the pooled P95 at every point: by 12.1% and 4.1% at 30/s and by 62.5% and 3.8% at 40/s. Session by
session it was higher in 8 of 12 comparisons, including all three sessions for eight-document requests at 30/s. The
largest change, +78.5% for eight-document requests at 40/s, comes from the first session, in which padding off also
lost to four patches. Padding off beat four patches at every pooled point (P95 5% to 14% lower), padding on at three
of four. Padding also changes the FA tile choice and matmul kernels for some batch sizes (section 2.7); these runs
logged no batch sizes, and their batches do not start from an empty cache, so the share of batches affected is unknown.

![RTX 5080 Nsight Compute FA attribution and concurrent mixed-load P95 with and without 0007 padding](figures/kernels-and-padding.png)

*The upper panel shows median FA main-kernel time and SM balance on RTX 5080. The lower panel shows pooled P95 for
each request size at both N=8 arrival rates, with N=32 arrivals fixed at two per second. The percentage under each group shows
the P95 change from enabling padding on the uncapped cache.*
[Nsight Compute measurements](../results/profile/fa_ncu_main.json) ·
[Pooled and per-session results](../results/graph-mixed-load/summary-0006-nocap.json) ·
[Raw requests and settings](../results/graph-mixed-load/runs-0006-nocap.tar.gz)

### 4.14 End-to-end tool selection

A Qwen3-8B planner and the 0.6B reranker shared the RTX 5080 on a 32-tool SQLite task. Replacing the stock
reranker with the five-patch build cut warm-cache end-to-end P95 from 375.6 to 314.3 ms and preserved every generated
tool call and returned value on 64 paired attempts. The direct planner used less memory and had the lowest median.
[Agent benchmark, results and reproduction](tool-agent.md#results-on-the-rtx-5080)

### 4.15 Weight and KV cache quantization

**Models.** `convert_hf_to_gguf.py` at b94959a converted the Hugging Face checkpoints of section 3 to F16 GGUF
files, and `llama-quantize` at b94959a made Q8_0, Q4_K_M and IQ4_XS models from them
([`scripts/quant_matrix.sh`](../scripts/quant_matrix.sh)). The two 4-bit models use an importance matrix that
`llama-imatrix` computed on 640 rerank prompts of the dev queries (270 chunks of 512 tokens), and keep the two-row
rank head `cls.output` at q8_0. The held-out queries share candidate tools with the dev queries, so the importance
matrix has seen the held-out documents, though not the held-out queries. A Q4_K_M made without the importance matrix,
with the same q8_0 rank head, shows what the matrix does on the held-out half (edge regression below): with it, the
logits stay closer to the reference (P95 |Δlogit| at N=32 1.45 against 2.35), but `apibank_query_64` flips
decisively, which does not happen without it. Part of the closer logits may come from the overlap; this comparison
cannot separate the overlap from the general benefit of an importance matrix. The manifests hold every command and
the SHA256 of every input and output. [Manifests and quantize logs](../results/quant/models/)

**Protocol.** Each configuration ran `ab_holdout.sh` with stock and the patched server (2 sessions of 5 rounds), in
two passes in opposite configuration order, so each server and configuration has 20 rounds of the 20 held-out
queries at N = 1, 8 and 32. Accuracy compares each configuration with F16 weights and an F16 KV cache (0.6B) or with
Q8_0 weights (4B), on the same server. Scores did not change between the two passes (largest logit difference 0 for
the references of both servers), so the differences below are reproducible for these request orders. Batching
still moves a reference's own scores between rounds, by up to 0.18 logit (F16), 0.67 (Q8_0 weights) and 0.34 (4B) at
N=32 on the patched server, which is the noise floor of the logit columns. A top-1 flip is
decisive when the reference ranks its own top-1 at least 0.5 logit above the new top-1. The patched server of
sections 4.15 and 4.16 is `graph6`: 0001 to 0006 with the padding of 0007 on, before the final revision of the
startup guard and of the 0006 cache cap; section 6 checks that the revision does not change these runs.

Patched server, against the reference of its model size:

| Model | Weights | KV cache | Top-1 N=8 / N=32 | Decisive flips N=8 / N=32 | Max \|Δlogit\| N=32 | Kendall τ_b N=32 | nDCG@10 change N=32 | N=32 documents/s | N=32 P95 (ms) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B | F16 | F16 | reference | | | | | 400 | 138.0 |
| 0.6B | Q8_0 | F16 | 0.95 / 1.00 | 0 / 0 | 0.63 | 0.955 | +0.0020 | 426 | 127.7 |
| 0.6B | Q4_K_M | F16 | 0.90 / 0.95 | 1 / 1 | 3.89 | 0.799 | +0.0075 | 402 | 135.6 |
| 0.6B | IQ4_XS | F16 | 0.90 / 0.95 | 1 / 1 | 4.24 | 0.792 | +0.0284 | 416 | 132.9 |
| 0.6B | Q8_0 | q8_0 | 0.95 / 1.00 | 0 / 0 | 1.15 | 0.942 | +0.0025 | 375 | 148.0 |
| 0.6B | Q8_0 | q4_0 | 0.30 / 0.20 | 14 / 15 | 15.96 | 0.174 | -0.2944 | 387 | 139.2 |
| 0.6B | Q4_K_M | q8_0 | 0.90 / 0.95 | 1 / 1 | 3.69 | 0.806 | +0.0072 | 355 | 152.0 |
| 4B | Q8_0 | F16 | reference | | | | | 108 | 522.4 |
| 4B | Q4_K_M | F16 | 0.95 / 1.00 | 1 / 0 | 2.60 | 0.848 | +0.0002 | 99 | 560.3 |
| 4B | Q4_K_M | q8_0 | 0.95 / 1.00 | 1 / 0 | 2.63 | 0.852 | -0.0002 | 95 | 586.8 |

- **Q8_0 weights keep the F16 ranking.** No decisive flip. The one top-1 change, `metatool_which_query_80` at N=8, is
  a near tie in F16 (0.41 logit) that every quantized 0.6B model flips.
- **4-bit weights made with the dev importance matrix change one decisive top-1.** Q4_K_M and IQ4_XS both move
  `apibank_query_64` to another tool (F16 margin 0.69 to 0.92 logit), and the 4B Q4_K_M flips the same query at N=8
  (Q8_0 margin 0.50). A 0.6B Q4_K_M without the importance matrix keeps that top-1 (edge regression below); the 4B
  model has no such control. Logits move by
  up to 4.2, and Kendall τ_b drops to about 0.8 (0.6B) and 0.85 (4B), while nDCG@10 does not fall. The edge checks
  (no decisive flip) fail these models. Stock gives the same picture: Q4_K_M flips `apibank_query_64` at N=8 there
  too.
- **A q8_0 KV cache alone keeps the ranking.** Compared with the same weights and an F16 cache, it changes no top-1
  at N=8 or 32 on the patched server, for Q8_0 and Q4_K_M weights and for the 4B model, and moves logits by at most
  1.1. On stock it flips one near tie (0.03 logit).
- **A q4_0 KV cache breaks the ranking of this model,** on both servers: top-1 agreement 0.20 at N=32, decisive
  flips on 15 (patched) and 16 (stock) of 20 queries, logits moved by up to 16 (patched) and 15 (stock), and by 12
  to 15 already at N=1. llama.cpp applies its Hadamard rotation to
  quantized K and V by default, so the failure happens with the rotation on. We did not look for the cause.
- **4-bit weights save memory, not time.** Batched prefill on this GPU is compute-bound: the patched server's N=32
  throughput is 426 documents/s with Q8_0, 402 with Q4_K_M, 416 with IQ4_XS and 400 with F16; the 4B model gives 108
  (Q8_0) and 99 (Q4_K_M). Q4_K_M weights take 372 MiB on the GPU instead of 604 MiB (section 4.16).
- **The patches keep their gains with every format.** Against stock in the same sessions, the patched server cut
  N=32 P95 by 36% to 38% (0.6B) and 29% to 32% (4B), and raised N=32 throughput by 80% to 87% (0.6B) and 70% to 72%
  (4B).

The configurations ran one after another, so comparisons between them cross sessions; the two passes in opposite
order balance slow drift. [Pooled comparisons, settings and the raw runs](../results/quant/matrix/)

**What a quantized KV cache costs on CUDA.** A q8_0 cache needs 1,904 MiB instead of 3,584 MiB for 32,768 cells, and
the N=32 P95 rose 16% pooled over the two passes (127.7 to 148.0 ms; 12% and 23% in the two passes, 10% in the
power window of section 4.16). The masked-block skipping of 0003 stays active: the scan kernel ran 1,400
times with either cache, and the FA kernel reads K and V converted to F16. An Nsight Systems trace of one held-out
N=32 round (`--cuda-graph-trace=node`) shows where the time goes:

| Kernel time in one N=32 round | F16 KV | q8_0 KV |
| --- | ---: | ---: |
| All kernels | 1,133.8 ms | 1,257.4 ms (+10.9%) |
| Writing K and V into the cache | 16.5 ms (`k_set_rows`, V only) | 136.0 ms (`k_set_rows_quant`, K and V) |
| RMS norm and RoPE of Q and K | 169.1 ms (K written to the F16 cache by the fused kernel) | 161.5 ms |
| Hadamard rotation (`fwht_cuda`) | | 40.0 ms |
| Converting the cache to F16 for FA | | 7.7 ms |
| FA kernel | 226.3 ms | 214.3 ms |
| Masked-block scan (0003) | 18.1 ms | 22.9 ms |

With an F16 cache, the fused RMS norm and RoPE kernel writes K straight into the cache. With a q8_0 cache it writes
F32, and a separate kernel quantizes K and V into the cache; that write and the rotation make up most of the extra
time. [Kernel tables](../results/quant/nsys/)

**Edge regression.** `scripts/edge_regression.sh` checked the local models against the ggml-org Q8_0 file of
section 3 (3 rounds, holdout):

| Configuration | Server | Result | Top-1 N=8 / N=32 | Decisive flips | Max \|Δscore\| | P95 \|Δlogit\| N=32 | Kendall τ_b N=32 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| local Q8_0 | stock | pass | 1.00 / 1.00 | 0 | 0.0000 | 0.00 | 1.000 |
| local Q8_0 | patched | pass | 1.00 / 1.00 | 0 | 0.2075 | 0.21 | 0.961 |
| Q4_K_M with importance matrix | stock | fail | 0.95 / 1.00 | 1 | 0.5920 | 1.45 | 0.814 |
| Q4_K_M without importance matrix | stock | pass | 1.00 / 1.00 | 0 | 0.5317 | 2.35 | 0.805 |
| Q4_K_M without importance matrix, default q4_K rank head | stock | pass | 1.00 / 1.00 | 0 | 0.5438 | 2.51 | 0.805 |
| local 4B Q8_0 against the 4B of section 4.4 | stock | pass | 1.00 / 1.00 | 0 | 0.0221 | 0.15 | 0.974 |

The local Q8_0 file gives scores identical to ggml-org's on stock. The importance-matrix Q4_K_M and the control with the
default q4_K rank head ran again in a second edge regression with identical results. The rank head type barely matters:
the two models without an importance matrix differ only in it and rank alike. [Edge summaries and
runs](../results/edge/)

### 4.16 Power, energy and memory

`scripts/power_window.sh` measured each configuration in one window: 15 s idle, then 25 s of held-out N=32 requests sent
one at a time, with `nvidia-smi` board power every 100 ms. Energy per document is the mean board power under load
divided by documents per second, idle power included. Idle power ranged from 23.7 to 46.5 W between windows, so the
energy above idle is not comparable between them. `nvidia-smi` power is accurate to about ±5 W, and each configuration
ran one window, so differences of a few percent are not resolved. GPU memory is the process's own buffers in llama.cpp's
memory table at exit (`self`: model, KV cache and compute buffers). It leaves out about 1.4 GiB on the device that
llama.cpp does not attribute to these buffers (`unaccounted`, mostly the CUDA context and library workspaces).

| Configuration | Requests/s | Board power | Energy per document | N=32 P95 | KV cache | Model on GPU | GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B Q8_0, stock | 6.94 | 232.8 W | 1,048 mJ | 224.1 ms | 3,584 MiB | 604 MiB | 4,423 MiB |
| 0.6B Q8_0, patched | 13.47 | 251.9 W | 584 mJ | 127.2 ms | 3,584 MiB | 604 MiB | 4,427 MiB |
| 0.6B Q8_0, q8_0 KV, patched | 11.98 | 246.0 W | 642 mJ | 139.6 ms | 1,904 MiB | 604 MiB | 2,837 MiB |
| 0.6B Q4_K_M, patched | 12.89 | 248.0 W | 601 mJ | 130.7 ms | 3,584 MiB | 372 MiB | 4,196 MiB |
| 4B Q8_0, stock | 1.98 | 317.0 W | 4,991 mJ | 742.1 ms | 4,608 MiB | 4,076 MiB | 9,123 MiB |
| 4B Q8_0, patched | 3.44 | 333.5 W | 3,030 mJ | 500.9 ms | 4,608 MiB | 4,076 MiB | 9,130 MiB |

The patches cut energy per document by 44% (0.6B) and 39% (4B). The patched server evaluates about 40% fewer prompt
tokens for the same N=32 requests (section 4.1) and runs faster kernels, so it finishes them in a little more than half
the time. Board power under load was 8% and 5% higher; for the 0.6B model that is 19 W, less than the 22 W by which idle
power differed between those two windows. A q8_0 KV cache saved 1,590 MiB of GPU memory and cost 11% of the request
rate; Q4_K_M weights saved 231 MiB. The 32,768-cell KV cache is the largest item for the 0.6B model, so `-c` is the main
lever on its memory. Peak resident host memory was 968 MiB (0.6B Q8_0; 923 MiB with Q4_K_M) and 4,440 MiB (4B), most of
it the memory-mapped model file. [Power windows and settings](../results/power/)

### 4.17 Apple Silicon (M5 Metal and CPU)

**Setup.** Measured on an Apple M5 MacBook Air (`Mac17,4`, 10 cores: 4 Super and 6 Efficiency, 24 GB unified memory,
macOS 26.6.2, Metal 4), plugged into AC power with low power mode off and the same `-np 32 -kvu -b 8192 -ub 2048
-c 32768` flags and frozen ToolRet workload as the RTX 5080 runs. Three `llama-server` binaries were built from
`b94959a`: Metal `stock`, Metal `patched` (patches `0001` to `0006`), and a CPU build (`BACKEND=cpu`,
`-DGGML_BLAS=OFF`): no Metal and no BLAS backend, so matrix multiplies run in ggml's CPU kernels, while the CPU
backend still calls Accelerate's vector routines for some element-wise ops (`GGML_ACCELERATE` is on by default, and
the server logs `ACCELERATE = 1`). On Metal and CPU, `0003` to `0006` are not compiled in (Metal FA already
skips fully masked blocks), so this isolates the server patches `0001` and `0002`. Both Metal and CPU patched servers
evaluate `550,964` prompt tokens per held-out session instead of stock's `898,150` (-38.7%), matching CUDA.

**Rotated Metal latency and throughput (`ab_holdout.sh`, 2 sessions x 5 rounds, Q8_0):**

| Model | N | Stock P50 / P95 (ms) | Patched P50 / P95 (ms) | P95 change (95% CI) | Throughput | Top-1 | Max \|Δscore\| |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 0.6B | 1 | 37.2 / 57.0 | 37.2 / 57.3 | +0.5% (-4.5% to +6.5%) | -0.8% | 1.00 | 0.0000 |
| 0.6B | 8 | 293.5 / 410.8 | 152.6 / 303.1 | -26.2% (-28.8% to -21.1%) | +58.7% | 1.00 | 0.0025 |
| 0.6B | 32 | 1,292.0 / 1,653.3 | 623.6 / 1,276.6 | -22.8% (-25.0% to -19.5%) | +58.2% | 1.00 | 0.0043 |
| 4B | 1 | 279.9 / 477.6 | 281.0 / 439.9 | -7.9% (-12.6% to +2.4%) | +3.9% | 1.00 | 0.0000 |
| 4B | 8 | 2,364.8 / 3,432.2 | 1,227.6 / 2,400.4 | -30.1% (-37.1% to -26.9%) | +64.4% | 1.00 | 0.0010 |
| 4B | 32 | 10,811.0 / 15,401.8 | 5,716.6 / 9,878.4 | -35.9% (-40.0% to -25.0%) | +65.0% | 1.00 | 0.0021 |

At N=32 on MetaTool, where the shared query prefix makes up most of the prompt, patched throughput rose +230.5% (0.6B,
P95 1,373.5 to 262.0 ms, -80.9%) and +239.0% (4B, P95 11,409.5 to 2,061.3 ms, -81.9%); on APIBank it rose +25.8%
(0.6B) and +32.2% (4B). On both models, top-1 agreement was 1.00 at every N with `0.0000` nDCG@10 change and no N=1
regression. During the 74-minute 4B run, macOS swap usage rose from 330.9 to 2,080.6 MiB as background pages moved out
for the wired Metal buffers, and `stock` Session 2 rounds 0 and 1 spiked briefly (13.5 and 11.2 s median, 18.9 s max)
before returning to 10.8 to 10.9 s in rounds 2 to 4, inflating the pooled stock N=32 P95. In Session 1 alone, where
stock ran first without spikes, patched still raised 4B N=32 throughput by +58.8% (3.68 to 5.84 documents/s) and cut
N=32 P95 by 24.0% (12,993.9 to 9,869.8 ms). [Rotated Metal A/B runs](../results/apple-silicon/)

**Cross-platform quantization and CPU accuracy (`edge_regression.sh`, 3 rounds, holdout).** All GGUF files were copied
byte-for-byte from the RTX 5080 build (verified by SHA-256) rather than re-quantized on macOS. The 0.6B run compares
every Apple Silicon configuration against the RTX 5080 CUDA F16 reference (`results/quant/matrix/c1/stock.jsonl`); the
4B run compares against `metal-stock-4b-q8`:

| Configuration | Reference | Result | Top-1 N=8 / N=32 | Decisive flips N=8 / N=32 | Max \|Δlogit\| N=32 | Kendall τ_b N=32 | nDCG@10 change N=32 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| 0.6B F16, Metal stock | RTX 5080 F16 | pass | 1.00 / 1.00 | 0 / 0 | 0.12 | 0.990 | +0.0000 |
| 0.6B F16, Metal patched | RTX 5080 F16 | pass | 1.00 / 1.00 | 0 / 0 | 0.12 | 0.990 | +0.0000 |
| 0.6B Q8_0, Metal stock | RTX 5080 F16 | pass | 1.00 / 1.00 | 0 / 0 | 0.38 | 0.971 | +0.0016 |
| 0.6B Q8_0, Metal patched | RTX 5080 F16 | pass | 1.00 / 1.00 | 0 / 0 | 0.38 | 0.970 | +0.0016 |
| 0.6B Q8_0, q8_0 KV, Metal patched | RTX 5080 F16 | pass | 1.00 / 1.00 | 0 / 0 | 0.54 | 0.954 | +0.0002 |
| 0.6B Q4_K_M (imatrix), Metal patched | RTX 5080 F16 | fail | 0.90 / 0.95 | 1 / 1 | 3.44 | 0.813 | +0.0079 |
| 0.6B Q4_K_M (no imatrix), Metal patched | RTX 5080 F16 | pass | 0.95 / 1.00 | 0 / 0 | 3.15 | 0.807 | +0.0148 |
| 0.6B IQ4_XS (imatrix), Metal patched | RTX 5080 F16 | fail | 0.90 / 0.95 | 1 / 1 | 4.53 | 0.797 | +0.0276 |
| 0.6B Q8_0, CPU patched | RTX 5080 F16 | pass | 0.95 / 1.00 | 0 / 0 | 0.58 | 0.954 | +0.0019 |
| 4B Q8_0, Metal patched | M5 4B Q8_0 stock | pass | 1.00 / 1.00 | 0 / 0 | 0.02 | 1.000 | +0.0000 |
| 4B Q4_K_M (imatrix), Metal patched | M5 4B Q8_0 stock | fail | 0.95 / 1.00 | 1 / 0 | 2.62 | 0.856 | +0.0000 |
| 4B Q4_K_M (imatrix), q8_0 KV, Metal patched | M5 4B Q8_0 stock | fail | 0.95 / 1.00 | 1 / 0 | 2.65 | 0.853 | +0.0000 |

Every accuracy outcome from section 4.15 reproduced on Apple Silicon down to the flipped query IDs. Metal F16 and Q8_0
matched the CUDA F16 reference with 1.00 top-1 agreement and zero flips; CPU Q8_0 passed with 1 near-tie flip
at N=8 (`metatool_which_query_80`, reference margin 0.394 logit) and 1.00 top-1 at N=32. The dev-imatrix `Q4_K_M` and
`IQ4_XS` models failed on `apibank_query_64` (N=8 and N=32 on 0.6B, N=8 on 4B), while the 0.6B no-imatrix control
passed with zero decisive flips. Comparing `q8_0` KV directly against F16 KV on the same Metal weights changed zero
top-1 rankings at N=8 and N=32 on both 0.6B (Kendall τ_b 0.964, max |Δlogit| 0.465) and 4B (`Q4_K_M`, Kendall τ_b
0.986, max |Δlogit| 0.224, `0.0000` nDCG@10 change). [Apple Silicon edge summaries](../results/apple-silicon/)

**SoC power, energy, unified memory and sustained 300 s thermal behavior (`power_window.sh`).** `powermetrics` sampled
CPU, GPU and ANE power every 200 ms, which reports SoC sensor power rather than wall power and is not directly
comparable with RTX 5080 board power. The 0.6B Metal burst windows used `LOAD_SECONDS=25` (matching section 4.16, 28 to
43 requests); the slower CPU and 4B windows used `LOAD_SECONDS=120` so each window covered 16 to 28 shuffled
requests without overrunning the sampler margin. Two 300 s windows (`LOAD_SECONDS=300`) tested sustained fanless
throttling on 0.6B Q8_0:

| Configuration | Window | Requests/s | Documents/s | SoC power (CPU / GPU) | Energy per document | N=32 P95 | KV cache | Peak physical footprint |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0.6B Q8_0, Metal stock | 25 s | 1.07 | 34.13 | 17.65 W (0.90 / 16.75) | 517.1 mJ | 1,442.2 ms | 3,584 MiB | 3,789 MiB |
| 0.6B Q8_0, Metal patched | 25 s | 1.70 | 54.42 | 17.68 W (0.91 / 16.78) | 324.9 mJ | 1,099.5 ms | 3,584 MiB | 3,789 MiB |
| 0.6B Q8_0, q8_0 KV, Metal patched | 25 s | 1.50 | 47.89 | 16.92 W (0.91 / 16.01) | 353.2 mJ | 1,203.3 ms | 1,904 MiB | 2,150 MiB |
| 0.6B Q4_K_M, Metal patched | 25 s | 1.53 | 48.97 | 17.54 W (0.89 / 16.65) | 358.2 mJ | 1,173.1 ms | 3,584 MiB | 3,789 MiB |
| 0.6B Q8_0, CPU patched | 120 s | 0.17 | 5.49 | 13.84 W (13.84 / 0.00) | 2,520.3 mJ | 10,104.8 ms | 3,584 MiB | 4,301 MiB |
| 4B Q8_0, Metal stock | 120 s | 0.13 | 4.17 | 11.17 W (0.47 / 10.70) | 2,676.2 mJ | 11,641.7 ms | 4,608 MiB | 4,813 MiB |
| 4B Q8_0, Metal patched | 120 s | 0.23 | 7.27 | 10.55 W (0.26 / 10.29) | 1,450.3 mJ | 8,381.6 ms | 4,608 MiB | 4,813 MiB |
| 4B Q4_K_M, q8_0 KV, Metal patched | 120 s | 0.21 | 6.69 | 10.17 W (0.32 / 9.85) | 1,520.5 mJ | 9,589.0 ms | 2,448 MiB | 2,662 MiB |
| 0.6B Q8_0, Metal stock (thermal) | 300 s | 0.86 | 27.58 | 11.13 W (0.74 / 10.39) | 403.5 mJ | 1,801.7 ms | 3,584 MiB | 3,789 MiB |
| 0.6B Q8_0, Metal patched (thermal) | 300 s | 1.40 | 44.72 | 12.56 W (0.79 / 11.76) | 280.7 mJ | 1,329.3 ms | 3,584 MiB | 3,789 MiB |

- **Energy reduction.** In the 25 s 0.6B burst, both Metal builds drew 17.7 W and the patches cut energy per document by
  37.2% (517.1 to 324.9 mJ/doc). In the 120 s 4B windows (both spending 46% to 48% of samples in `Heavy` thermal
  pressure at 10.6 to 11.2 W), raw energy per document fell 45.8% (2,676.2 to 1,450.3 mJ/doc); `patch-4b-q8` happened to
  draw 15 MetaTool and 13 APIBank queries against `stock-4b-q8`'s 8 and 8, and weighting the two domains equally puts
  the 4B reduction at 43.0% (2,672.0 to 1,522.5 mJ/doc). The CPU build drew 13.84 W CPU and 0.00 W GPU (confirming zero
  Metal offload) and used 2,520.3 mJ/doc, 7.8x Metal patched at 9.9x lower throughput. ANE power was 0.00 W in all
  windows, and idle SoC power ranged from 0.05 to 0.54 W.
- **Unified memory.** On Metal, `llama.cpp` reserved 4,706 MiB (0.6B) to 5,054 MiB (4B) of virtual compute scratch
  (`exit/MTL0 self` 8,894 MiB for 0.6B Q8_0 and 13,738 MiB for 4B Q8_0), but `vmmap --summary` shows 4.9 GiB of
  writable allocations stayed unallocated and the memory-mapped GGUF weights stayed clean file-backed pages. Actual
  peak physical footprint was therefore dominated by the KV cache: 3,789 MiB (0.6B F16 KV) and 4,813 MiB (4B F16 KV).
  Switching to a `q8_0` KV cache cut peak physical footprint by 43.2% on 0.6B (to 2,150 MiB) and 44.7% on 4B (`Q4_K_M`,
  to 2,662 MiB). The CPU build with Q8_0 had a higher physical footprint (4,301 MiB) than Metal (3,789 MiB) because the CPU
  backend repacked 446 MiB of weights into dirty anonymous memory (`CPU_REPACK`).
- **Sustained 300 s thermal behavior.** Over 5 minutes on the fanless chassis, SoC power settled down from ~17.7 W to
  9.1 to 10.0 W, lowering throughput by 18% to 19% relative to the 25 s burst while improving energy efficiency per
  document (a lower voltage/frequency operating point). `stock-06` started in `Moderate` pressure (60 s after the 4B
  windows). Its first `Heavy` sample came at 60.5 s. After a 120 s cool-down, `patch-06` started in `Nominal`
  pressure and recorded its first `Heavy` sample at 108.8 s. Comparing the thermally settled final minute (`240-301 s`, both in
  `Heavy` pressure at 9.23 vs 9.89 W) confirms the full-window gain: patched sustained 41.25 vs 25.90 documents/s
  (+59.3%) at 239.8 vs 356.3 mJ/doc (-32.7%). [Power and thermal windows](../results/apple-silicon/)

![Cross-platform 0.6B quantization accuracy and Apple M5 300 s sustained fanless thermal power and throughput](figures/edge-quant-thermal.png)

*The upper panel shows mean Kendall τ_b against CUDA F16 over 20 queries at N=32. Each CUDA run uses the matching
F16 server build. The no-imatrix CUDA control ran on stock, and the other CUDA candidates ran on the patched build.
M5 uses stock CUDA F16 as its reference. Counts give decisive top-1 flips (reference margin ≥ 0.5 logit).
M5 footprint is the peak from `vmmap --summary`. The lower plots show SoC power and throughput in 10 s bins.
The early shaded bands mark the first bin containing a Heavy sample for stock and patched. The bottom labels give throughput
and energy per document in the final minute.*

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

- **FA numerics.** All 4,464 `FLASH_ATTN_EXT` cases pass against the CPU reference on the RTX 5080 with patches
  0001 to 0006 on b94959a. They cover multiple sequences, shared prefixes, hidden leading positions and several
  sequences in one kv_rows list. The two multi-word bitmap cases use 1,024 queries each. Separate Nsight traces
  confirm that both launch the masked-block scan. It uses two 32-bit words at 12,288 K/V positions and three at
  20,480. [Case results and kernel traces](../results/tests/test-backend-ops-fa-rtx5080.txt) · [Full test log](../results/tests/test-backend-ops-fa-rtx5080.log.gz)
- **The tests reach the skipping paths.** During development three deliberately injected errors were each caught
  by the new cases: ending every CUDA block one K/V unit early, shortening the order after the hole by one block,
  and shortening the order from `KV_min` by one block. The cases without GQA passed under all three, as they should,
  since that kernel does not skip.
- **Server tests.** All 12 tests of 0001 and 0002 pass on the RTX 5080 (`split6`), Apple M5 Metal and Apple M5 CPU
  with Qwen3-Reranker-0.6B. On both stock GPU builds, the same six tests fail on the prompt-token counts and the
  other six pass. The concurrent test detects sharing under overlapping requests. The prompt-cache test detects
  sharing with unified KV and checks that split KV evaluates every prompt token.
  [CUDA patched](../results/tests/server-tests-rtx5080-split6.txt) · [CUDA stock](../results/tests/server-tests-rtx5080-stock.txt) · [M5 Metal](../results/tests/server-tests-m5-metal.txt) · [M5 CPU](../results/tests/server-tests-m5-cpu.txt) · [M5 stock](../results/tests/server-tests-m5-metal-stock.txt)

  The Qwen3 tests are marked `slow`. Upstream's other rerank tests use a non-causal model, which never shares.
  During development a temporary assertion required every finished rerank task's sequence to span exactly the
  positions of its prompt; it held through the tests, the benchmark load and the mixed load. The standalone
  `upstream/0001` on `4663f9c` passes its 9 slow tests and its `test-server-component` case on Apple M5 Metal, and
  stock `4663f9c` fails the same 6 sharing tests on the token counts
  (`results/tests/server-tests-upstream-0001-4663f9c-m5.txt`, `server-tests-upstream-stock-4663f9c-m5.txt` and
  `test-server-component-upstream-0001-4663f9c-m5.txt`). Between `b94959a` and `4663f9c`, only commit `225a5345b`
  changes batching, in the branch for slots that cannot split, which a slot that shares a prefix never reaches.
  On llama.cpp master `0c8a972` (2026-12-05), `upstream/0001` applies with a three-way merge and no conflicts. It
  passes all 27 tests of its `test_rerank.py`, the 9 above and upstream's 18 with the non-causal
  jina-reranker-v1-tiny-en, and `test-server-component` (61 tests, 298 assertions) on the RTX 5080 and in a CPU build
  with AddressSanitizer and UndefinedBehaviorSanitizer, whose output holds no sanitizer report. Stock `0c8a972` fails
  the same 6 sharing tests and passes the other 21 (`results/tests/server-tests-upstream-0001-0c8a972-rtx5080.txt`,
  `server-tests-upstream-0001-0c8a972-asan-ubsan.txt`, `server-tests-upstream-stock-0c8a972-rtx5080.txt` and
  `test-server-component-upstream-0001-0c8a972-{rtx5080,asan-ubsan}.txt`).
- **Scores.** Sharing changes how sequences are batched, which changes rounding (`results/tests/score-batching.txt`).
  Sent together instead of one at a time, the 32 documents of a request move by up to 0.62 in logit space in stock
  and by up to 0.77 with the patches, with nearly the same distribution (P95 0.25 and 0.23). The largest change, on
  `apibank_query_64/apibank_tool_14`, is a candidate that stock itself moves by 0.955 without flash attention and by
  0.545 on the CPU. With one slot (no sharing) 0002's scores are bit-identical to requests of one document.
- **CUDA Graph cache and padding (0005 to 0007).** These tests start servers with verbose logging. The tests that count
  graphs also set `GGML_CUDA_GRAPH_DEBUG=1` and read the server log from the first request on, which leaves out the
  warm-up graph; the others read the whole log, including the startup `rerank graph buckets` line. All of them run the
  server on one CUDA device, since each device keeps a graph cache of its own. The test of 0005 sends four prompts of
  105, 175, 235 and 335 tokens in turn, three times: each shape is captured exactly once, no warmup is reset, and the
  three rounds give identical scores. The test of 0006 allows two cached graphs and sends each prompt three times in a
  row, twice: each shape has exactly one cache key, which is evicted, created again and captured again in the second
  pass, with no warmup reset and unchanged scores. The tests of 0007: with padding off and on, the same requests
  evaluate and count the same prompt tokens and give scores equal within the batching tolerance, and every padded decode
  leaves no position in the pad sequence and no output flag for llama to override. Three requests of each of the four
  prompts pad to the buckets 128, 192, 256 and 384, capture exactly one graph per bucket, never reset a warmup, and give
  identical scores. A padded batch that finds no KV slot (768 cells, a 767-token prompt in batches of 400) is decoded
  again without padding and scores exactly like a server without padding. The guard reports the expected reason with all
  layers on the GPU, with no layer on the GPU, with `--device none`, with `GGML_CUDA_DISABLE_GRAPHS` and with a split KV
  cache. The cache tests skip on builds without a CUDA device with CUDA graphs; a test that needs padding fails, not
  skips, on a server that lists a CUDA device with CUDA graphs and does not pad. Of the tests of 0001, 0002 and 0005 to
  0007, 13 pass on 0001 to 0005, 14 on 0001 to 0006 and 22 on 0001 to 0007. On a CPU-only build of 0001 to 0007 the five
  guard tests and the first case of the tokenizer test pass, and the five tests that need CUDA graphs skip. As negative
  controls, the four-patch build fails all 10 CUDA Graph tests, and 0001 to 0005 fails the test of 0006 because each
  shape there has two keys, the second from `graph_optimize` (8 keys for 4 shapes;
  `results/tests/server-tests-{0005,0006,0007,0007-cpu,0004-negative,0005-negative}.txt`). Before the guard existed, all
  12 tests of 0001 and 0002 passed on the recorded five-patch binary (`results/tests/server-tests-graph.txt`). In the
  held-out A/B (`results/cuda-graph/`), `all` and `graph` both evaluate exactly 550,964 prompt tokens per session, and
  `top-1` agreement against `stock` is 100% at N=1, N=8, and N=32 (`dNDCG@10 = +0.0002` at N=32; N=1 `max|ds| = 0.0041`,
  `metatool` `0.0000`). Capturing 6 distinct buckets adds +14 MiB of GPU VRAM (~2.3 MiB per bucket), and
  `GGML_CUDA_GRAPH_CACHE_SIZE=4` bounds the delta back to +6 MiB by evicting uncaptured entries first, then the least
  recently used.
- **The published patches and the measured builds.** Sections 4.15, 4.16 and the held-out 4B A/B of section 4.4 ran
  `graph6`, which differs from the published 0001 to 0007 in the startup guard and in the default cache cap (64 instead
  of none). Their configurations offload everything with a unified KV cache, where the published guard enables padding,
  as the guard test above shows. With debug logging, `graph7` created 36 cache entries (29 captured graphs) over three
  held-out rounds at N = 1, 8 and 32, for the 0.6B and the 4B model alike, and evicted none, so `graph6`'s cap never
  applied with padding on. Without padding the same rounds need 84 entries (68 captured), and the dev rounds of section
  4.12 need 116: with no cap all 116 stayed cached and 91 were captured, against 59 captures and 196 evictions under a
  cap of 64. The `graph` runs of sections 4.11 to 4.13 and all `graph6` runs, including the held-out 4B A/B of section
  4.4, had a cap of 64; the `graph7`, `split6` and `split7` runs of sections 4.4, 4.12 and 4.13 had none. [Key
  counts](../results/graph-key/)
- **Other GPUs.** During development the FA translation units compiled without warnings for sm_75, sm_80, sm_89 and
  sm_90; they were not run there. HIP and MUSA compile the same files with `find_masked` always false and were not
  built.

## 7. Limitations and future work

- The CUDA patches (0003 to 0007) were measured on one GPU (RTX 5080, sm_120) under WSL2 and two model sizes; WSL2
  inflates launch overhead and absolute latencies, and register pressure differs on other NVIDIA architectures, so the
  single-sequence costs of 0003 need measuring there. Server patches 0001 and 0002, quantization accuracy and power were
  also measured on one fanless Apple Silicon laptop (M5 MacBook Air, section 4.17).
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
  256 queries (1024 without kv_rows) runs a search that finds nothing; long single sequences pay 0.4% to 0.9% in FA kernel time. A hint
  from the graph that the K/V view holds several sequences, as the sparse FA path already receives, and a kernel
  instance without the new call site would remove this cost. The scan also runs once per layer although all layers
  share the mask, as stock's does.
- 0003 covers the MMA path with multi-stage K/V loading only; models without GQA and Turing GPUs run the stock code.
  Ragged per-sequence K/V slices would make the hole search unnecessary on every backend, but need a new layout for
  the FA op.
- The 0004 rule (`n_kv <= 2 * n_q`) comes from three context lengths on one GPU. Stream-k is unbalanced on other
  architectures too; dividing it by visible work would replace the rule.
- The five-patch build (cache and padding) eliminates the CUDA launch and WDDM dispatch bubble on bucketed rerank
  shapes, cutting 0.6B N=1 P95 by 61.0% to 11.3 ms and N=8 `metatool` P95 by 50.9% to 17.0 ms (both below the P95 of
  vLLM APC-ON's runs from earlier sessions, section 4.11); at N=8 padding also changes FA and matmul kernels
  (section 2.7). On N=32 `apibank`, the remaining gap against default vLLM
  (122.5 vs 41.4 ms, also between sessions) comes from the benchmark resending each request unchanged in later rounds,
  where vLLM's prefix cache reuses the whole prompt. On cold unseen N=32 `apibank` requests `all` is faster than vLLM
  (section 4.10). Requests that spill past one `-ub 2048` ubatch also evaluate the prefix again (second point of this
  section). Matching vLLM on exact repeats would require keeping each request's whole-prompt KV across requests, which
  llama.cpp's server does not do for rerank tasks.
- By default the graph cache of 0006 is bounded only by its idle sweep, and its entry counts were measured only for
  requests sent one at a time (section 2.6). Generation, continuous batching and pipeline parallelism over several GPUs
  create more entries, and a failed `cudaGraphInstantiate` aborts the server. Catching an out-of-memory instantiate,
  dropping the other cached graphs and retrying once would turn the abort into a slower request. Counting live entries
  and the device's free memory under the load of section 4.13 would show what cap concurrent rerank load needs;
  `GGML_CUDA_GRAPH_DEBUG=1` logs new keys but not the sweep's evictions (section 2.5), so the count needs a log line in
  the sweep.
- The 0007 guard decides from the configuration at startup. It does not detect GPUs older than Volta or
  `GGML_CUDA_POOL_DEBUG`, under which ggml-cuda captures no graphs while the server still pads; `-sm none -mg -1`,
  which keeps the whole model on the CPU; a default device list that mixes CUDA with another GPU backend such as
  Vulkan (without `--device`, only RPC servers are detected); or the multi-GPU split modes `row` and `tensor`, which
  were not tested. When a padded decode finds no KV slot, the server
  first clears the cached prompts of idle slots, as for any failed decode, and then retries without padding; the
  unpadded decode alone might have fit without clearing them.
- The padding of 0007 is a tail optimization for single-document requests on a small model. Against 0001 to 0006, it
  shortened the 0.6B N=1 P95 by 19% on repeated held-out requests (12% on dev), by 25% on prompts sent once, and by 19%
  at N=8 MetaTool on dev. It cost about 2% of throughput at N=8 and 32 on held-out queries, raised the pooled P95 under
  concurrent mixed load at every load point, raised the 4B N=8 P95 by 9.6% on held-out queries and cost the 4B model 7%
  of throughput on prompts sent once (sections 4.4, 4.12 and 4.13), so it is an optional patch. The comparisons at N=8
  and 32 and under mixed load repeated the requests of 20 queries; with documents that never repeat, the cache alone
  captures fewer batch shapes, which was measured only at N=1. A rule that pads only where it pays, for example
  sequential single-document requests on a small model, would need a selection on dev and a held-out confirmation.
- The padded and unpadded runs also differ in the FA tile choice and matmul kernels on some batches (section 2.7), so
  the padding results do not isolate graph replay and pad compute. A setting that pads with graphs off, which the guard
  prevents, would isolate graph replay; logging the FA and matmul choices per batch would show which batches the kernel
  changes touch.
- Quantization, power and memory were measured with one workload on two hosts (RTX 5080 under WSL2 and an Apple M5
  MacBook Air, sections 4.15 to 4.17). RTX 5080 power is `nvidia-smi` board power in one 25-second window per
  configuration; Apple M5 power is `powermetrics` SoC sensor power (CPU, GPU and ANE, not wall power) in 25 s, 120 s
  and 300 s windows, so energy numbers are comparable on each host rather than as wall power between them. The
  importance matrix of the 4-bit models came from dev prompts whose candidate tools also appear in the held-out half
  (section 4.15).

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
| 4.10 Nsight 0.6B timeline and FA kernel breakdown | `scripts/nsys_rerank.sh`, `scripts/nsys_analyze.py` (`--gap-ms 12.0 --min-kernels 20` with `--skip 12` and `--skip 13` for the vLLM traces), `scripts/ncu_fa.sh` | `results/profile/` |
| 4.11 shape-bucketed CUDA Graph (five patches) | `scripts/ab_holdout.sh` | `results/cuda-graph/` |
| 4.12 padding off/on and confirmation; 4.4 4B development comparison | `bash scripts/graph_tail_ab.sh` (the 0006 repeats without a cap and the 4B run with `GGML_CUDA_GRAPH_CACHE_SIZE=0`, the 4B run with `MODEL`), `python3 scripts/graph_tail_summary.py` | `results/graph-tail/` |
| 4.13 concurrent mixed load with padding off/on | `bash scripts/graph_mixed_ab.sh`, `python3 scripts/graph_mixed_summary.py` | `results/graph-mixed-load/` |
| 4.14 end-to-end tool selection | `bash scripts/tool_agent_ab.sh`, `python3 scripts/tool_agent_summary.py` | [tool-agent traces and summaries](../results/tool-agent/) |
| 4.4 4B with the CUDA Graph patches | `scripts/ab_holdout.sh` with `MODEL` | `results/cuda-graph-4b/` |
| 4.4 and 4.12 held-out padding off/on | `SESSIONS=3 scripts/ab_holdout.sh` with `all`, `graph7` (no cache cap) and a wrapper that runs `graph7` with `LLAMA_RERANK_GRAPH_BUCKETS=0`, then `scripts/ab_compare.py` for off against on | `results/padding-holdout/` |
| 4.12 published 0001 to 0006 against `graph7` without padding; 2.7, 4.4 and 4.12 prompts sent once | `scripts/ab_holdout.sh` (prompts sent once: `SESSIONS=3 ROUNDS=1 SIZES=1 WARMUP_PARTITION=dev BENCH_ARGS=--each-candidate`), `scripts/ab_compare.py` | `results/patch-split/` |
| 2.6 and 6 CUDA graph cache keys | `scripts/bench_server.sh` with `GGML_CUDA_GRAPH_DEBUG=1` and `-lv 5` in `SERVER_ARGS`, `scripts/graph_cache_keys.py` | `results/graph-key/` |
| 2.7 kernel choices under padding | `python3 -I scripts/padding_kernel_choices.py keys/06-hold-b1.server.log keys/06-hold-b1.jsonl --model 0.6b`, and `4b-hold-b1` with `--model 4b`, on the files of `keys-final.tar.gz` | `results/graph-key/` |
| 4.15 quantization matrix | `scripts/quant_matrix.sh quantize`, then `run` twice (the second with `REVERSE=1`), `scripts/pool_runs.py`, `scripts/quant_compare.py`, `scripts/ab_compare.py` | `results/quant/` |
| 4.15 KV cache kernel tables | `nsys profile -t cuda --cuda-graph-trace=node` around one held-out N=32 round, `nsys stats --report cuda_gpu_kern_sum` | `results/quant/nsys/` |
| 4.15 edge regression | `scripts/edge_regression.sh` | `results/edge/` |
| 4.16 power, energy and memory | `scripts/power_window.sh` | `results/power/` |
| 4.17 Apple Silicon (M5 Metal and CPU) | `scripts/ab_holdout.sh`, `scripts/edge_regression.sh`, `scripts/power_window.sh`, `scripts/server_tests.sh` | [results/apple-silicon/](../results/apple-silicon/), `results/tests/server-tests-m5-{metal,cpu}.txt` |
| 6 server tests | `scripts/server_tests.sh NAME SERVER 'shared_prefix or tokenize_query_once or graph'`; the CPU and negative-control expressions are in the first line of each summary | `results/tests/` |
| Standalone 0001 under KV cache pressure on `4663f9c` | `bash scripts/prefix_capacity_ab.sh`, `python3 scripts/prefix_capacity_summary.py` | [paired requests, server logs and replay instructions](../results/prefix-capacity/) |
| Summary figures (sections 4.1, 4.13 and 4.17) | `uv run scripts/make_figures.py` | `docs/figures/` |

`python3 scripts/ab_compare.py results/ab-holdout/runs/stock.jsonl results/ab-holdout/runs/all.jsonl` recomputes
the table in 4.1 from the recorded runs without a GPU.

To verify the Nsight Compute and CUDA no-imatrix figure inputs from their archived measurements, run this from the
repository root. Both comparisons succeed silently when the regenerated JSON matches the committed file.

```sh
(
    set -eu
    repo=$PWD
    mkdir -p runs
    cd "$(mktemp -d runs/figure-inputs.XXXXXX)"
    ln -s "$repo/results" results
    tar -xzf results/profile/fa_ncu_csvs.tar.gz
    "$repo/scripts/ncu_fa.sh" . > fa_ncu_summary.txt
    cmp fa_ncu_main.json results/profile/fa_ncu_main.json
    tar -xzf results/edge/edge-ctl/runs.tar.gz edge-ctl/q4kmctl8.jsonl
    python3 "$repo/scripts/quant_compare.py" results/quant/matrix/c1/stock.jsonl edge-ctl/q4kmctl8.jsonl \
        --out acc-f16-q4kmctl8.json
    cmp acc-f16-q4kmctl8.json results/edge/edge-ctl/acc-f16-q4kmctl8.json
)
```
