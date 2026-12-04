# Edge regression, quantization and power

These scripts check whether a llama-server build, model file and KV cache type still rank like a reference, and
measure what the configuration costs in latency, power and memory. They are written for Linux or WSL2 with an NVIDIA
GPU, Linux CPU-only builds, and macOS (Metal or CPU, the system `/bin/bash` 3.2 and Python 3.9 or newer). The RTX 5080
results are in [sections 4.15 and 4.16 of the report](report.md#415-weight-and-kv-cache-quantization), and the Apple M5
Metal and CPU results are in [section 4.17](report.md#417-apple-silicon-m5-metal-and-cpu).

All scripts need the workload file (`data/cases.jsonl`, see the [README](../README.md#try-it)) and a reranker GGUF.
`edge_regression.sh`, `power_window.sh` and `quant_matrix.sh run` write a `settings.txt` with the hashes of the
servers (and of the binary behind a wrapper script) and models, the llama-server flags and the host, and refuse to
write into an existing output directory. `quant_matrix.sh quantize` records the same in a manifest instead and
refuses to overwrite an existing manifest, importance matrix or model.

## What the patches do on each backend

| Patch | CUDA | Metal and CPU |
| --- | --- | --- |
| 0001 shared query prefix, 0002 tokenize once | active | active (server code) |
| 0003 skip masked K/V blocks, 0004 whole tiles on sm_120 | active | not compiled in; Metal already skips fully masked blocks |
| 0005 CUDA Graph cache, 0006 key fix | active | not compiled in |
| optional 0007 rerank padding | active | the padding stays off: the server logs `rerank graph buckets: disabled (no CUDA device)` |

On Metal and on the CPU, the patched server therefore computes the same as stock apart from 0001 and 0002 (0007 only
reserves one unused sequence id and logs why padding is off). On a CUDA build the 0007 padding is also off when the
model or KV cache is not fully on the GPU (`-ngl`, after `--fit`, leaves a layer or the output layer on the CPU;
`-nkvo`; `--override-tensor`), when a selected device is not a CUDA device, when an RPC server is registered without
`--device`, when `GGML_CUDA_DISABLE_GRAPHS` is set, when the model is not causal or is recurrent or hybrid, with a
sliding-window KV cache without `--swa-full`, when the KV cache is not unified (`-kvu`), with a draft model, or with
`LLAMA_RERANK_GRAPH_BUCKETS=0`. The server logs the reason at startup (`rerank graph buckets: disabled (REASON)`).

`NGL=0` on a CUDA build is not a CPU arm: op offload, on by default, still runs every matrix multiply of 32 or more
tokens on the GPU. A CPU arm needs a `BACKEND=cpu` build.

## One-command regression

`scripts/edge_regression.sh OUT_DIR CONFIGS` runs each configuration of the file CONFIGS through
`bench_server.sh` (held-out queries, N = 1, 8 and 32, `ROUNDS` rounds, default 3), compares every configuration with
the first one, writes `summary.json` and `summary.md`, and exits with status 1 if any configuration fails a check.
One configuration per line:

```text
# NAME SERVER MODEL [VAR=VALUE...] [SERVER_ARGS...]
stock   /abs/llama.cpp-stock/build/bin/llama-server /abs/models/qwen3-reranker-0.6b-q8_0.gguf
patched /abs/llama.cpp/build/bin/llama-server       /abs/models/qwen3-reranker-0.6b-q8_0.gguf
kv-q8   /abs/llama.cpp/build/bin/llama-server       /abs/models/qwen3-reranker-0.6b-q8_0.gguf CTK=q8_0 CTV=q8_0
q4      /abs/llama.cpp/build/bin/llama-server       /abs/models/qwen3-reranker-0.6b-q4_k_m.gguf
```

Paths must be absolute and contain no spaces. `VAR=VALUE` words apply to that configuration only: `NGL`, `FA`,
`CTX`, `CTK` and `CTV` replace llama-server's `-ngl 99`, `-fa on`, `-c 32768`, `-ctk f16` and `-ctv f16`, and any
other variable, such as `LLAMA_RERANK_GRAPH_BUCKETS=0`, reaches the server's environment. Words after them replace
the benchmark flags `-np 32 -kvu -b 8192 -ub 2048`. `BUILD="DIR..."` builds llama-server in these trees first
(`BUILD_DIR` only with a single tree, since every tree would build into it), and `POWER=1` adds a power window per
configuration (see below).

**Checks.** Accuracy compares the median score of each (query, N, candidate) over the rounds with the reference.
A configuration fails when:

- top-1 agreement per query falls below `MIN_TOP1` (0.90) at N = 8 or 32;
- it makes more than `MAX_DECISIVE_FLIPS` (0) decisive top-1 flips: flips where the reference's own logit margin
  between its top-1 and the candidate's top-1 is at least `TIE_LOGIT` (0.5);
- the nDCG@10 change falls below `MIN_DNDCG` (-0.03);
- the run fails, returns fewer rows than expected, or its power window is invalid.

The thresholds leave room for rounding. Stock llama.cpp itself moves scores by up to 0.57 in logit space between
rounds of the same request, and a kernel-only change (patches 0003 and 0004) flips one near tie, 0.028 logit apart,
which a strict 98% top-1 rule would fail. Latency is one session per configuration in a fixed order, so the summary
shows it for orientation; publishable latency comparisons use `ab_holdout.sh`.

**Comparing platforms.** `REFERENCE=path/to/run.jsonl` compares every configuration with a recorded run instead of
the first configuration, for accuracy only. Use it to check a Metal or CPU build against the RTX 5080 F16 run.

## Quantization matrix

`BIN_DIR=DIR scripts/quant_matrix.sh quantize DIR/NAME-f16.gguf OUT_DIR`, with `llama-imatrix` and `llama-quantize`
in BIN_DIR, makes Q8_0, Q4_K_M and IQ4_XS models from one F16 reranker:

- It writes a calibration text from the dev queries (`scripts/make_calibration.py`, 640 prompts in the server's
  rerank format, no held-out query) and computes an importance matrix with `llama-imatrix` running the model as a
  causal LM. The two-row rank head `cls.output` gets no entry, and the 4-bit models keep it at q8_0
  (`--tensor-type 'cls\.output=q8_0'`).
- The held-out half shares candidate documents with the dev half, though not queries. `CONTROL=1` adds a Q4_K_M
  without the importance matrix and with the same q8_0 rank head, which differs from the imatrix model only by the
  importance matrix.
- `BASE.manifest.txt` holds every command, the tool versions, the host and the SHA256 of every input and output.
- A second model quantized into the same OUT_DIR reuses the calibration text, but only if
  `calib-dev.txt.cases-sha256` shows it was made from the same workload file.

`STOCK=BIN PATCHED=BIN MODELS=DIR scripts/quant_matrix.sh run OUT_DIR` runs the ten configurations through
`ab_holdout.sh`:

| Name | Model | Weights | KV cache |
| --- | --- | --- | --- |
| c1 | 0.6B | F16 | F16 |
| c2 | 0.6B | Q8_0 | F16 |
| c3 | 0.6B | Q4_K_M | F16 |
| c4 | 0.6B | IQ4_XS | F16 |
| c5 | 0.6B | Q8_0 | q8_0 |
| c6 | 0.6B | Q8_0 | q4_0 |
| c7 | 0.6B | Q4_K_M | q8_0 |
| d1 | 4B | Q8_0 | F16 |
| d2 | 4B | Q4_K_M | F16 |
| d3 | 4B | Q4_K_M | q8_0 |

It then compares each configuration's accuracy with the first of its model size (c1 or d1), and each quantized KV
cache with the same weights and an F16 cache (c5 and c6 with c2, c7 with c3, d3 with d2). `CONFIGS="c1 c5"` runs a
subset, and `REVERSE=1` runs the reverse order for a second pass; `scripts/pool_runs.py` pools the passes.

A quantized KV cache does not turn off 0003 on CUDA: the masked-block scan and the MMA kernel still run, on K and V
converted to F16. The cache needs about half (q8_0, 53%) or about a quarter (q4_0) of the memory. The cost is mostly on
the write side: quantizing each new K and V row into the cache (`k_set_rows_quant`) replaces the fused kernel that
writes the RoPE output straight into an F16 cache. Section 4.15 of the report has the Nsight Systems kernel table and
the latency, and shows that a q4_0 cache breaks the ranking of Qwen3-Reranker-0.6B.

## Power, energy and memory

`MODEL=model.gguf scripts/power_window.sh SERVER OUT_DIR` measures one configuration:

1. It starts the server with `-lv 4` for one round to record llama.cpp's buffer sizes and its memory table at exit.
2. It starts the server again at the default verbosity, sends one warm-up round and rests `SETTLE_SECONDS` (10).
3. It samples `IDLE_SECONDS` (15) of idle power, then `LOAD_SECONDS` (25) of N=32 held-out requests sent one at a
   time, trimming `TRIM_SECONDS` (1) at both ends.
4. `scripts/power_summary.py` writes `power.json`: idle and loaded power, requests and documents per second, energy
   per request and per document (total, and above idle), peak resident memory, and on macOS the peak physical
   footprint.

A window with no samples or fewer than 80% of the expected samples is invalid, and the script exits with status 1.
`LOAD_SECONDS=300` is the thermal run; `power.json` then also has latency and power per bucket of `BUCKET_SECONDS`
(10).

- **NVIDIA:** `nvidia-smi` every 100 ms gives board power. Its accuracy is about ±5 W, and on recent GPUs
  `power.draw` is a one-second average, so short windows under-resolve. The memory reported is device-wide.
- **macOS:** `powermetrics` every 200 ms gives CPU, GPU and ANE power, which are estimates of the SoC's own
  sensors, not wall power. It needs root: run `sudo -v` first, and again for runs longer than the sudo timeout.

## Apple Silicon

Build stock and patched llama.cpp at `b94959a` with Metal, plus a CPU-only arm:

```sh
git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout b94959a64d011915d77a5381c7d4846dcda99530
cp -r llama.cpp llama.cpp-stock
scripts/apply_patches.sh llama.cpp
scripts/build.sh llama.cpp-stock llama-server          # BACKEND defaults to metal on macOS
scripts/build.sh llama.cpp llama-server
BACKEND=cpu BUILD_DIR="$PWD/llama.cpp/build-cpu" CMAKE_ARGS=-DGGML_BLAS=OFF scripts/build.sh llama.cpp llama-server
```

`NGL=0` on a Metal build is not a CPU baseline. F16 matrix multiplies of 32 or more tokens then run on Accelerate,
which is on by default on Apple. Q8_0 layer weights are repacked for the ggml CPU kernels, and Metal can still take
the classifier head once 32 or more sequences are pooled. The `BACKEND=cpu` build with `-DGGML_BLAS=OFF` runs
the matrix multiplies in ggml's CPU kernels; the CPU backend still calls Accelerate's vector routines for some
element-wise ops (`ACCELERATE = 1` in the server log) unless `-DGGML_ACCELERATE=OFF` is added too. To confirm where
each matrix multiply runs, start the server with `GGML_SCHED_DEBUG=2`; a Q8_0 model logs a `CPU_REPACK model buffer
size` line.

Copy the GGUF files from the machine that made them instead of quantizing again: `llama-imatrix` on another backend
computes a slightly different importance matrix, and so different 4-bit files. Check them against the SHA256 lines of
the manifest. A first comparison:

```sh
sudo -v
POWER=1 REFERENCE=/abs/rtx/c1/stock.jsonl scripts/edge_regression.sh runs/m-edge m-configs.txt
```

with `m-configs.txt` naming the Metal stock and patched builds with the F16, Q8_0 and Q4_K_M models, a `CTK=q8_0
CTV=q8_0` line, and the CPU build. A 32,768-token F16 KV cache takes 3.5 GiB for the 0.6B model and 4.5 GiB for
the 4B model on top of the weights; `CTX` lowers it.
