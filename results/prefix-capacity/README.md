# Standalone prefix sharing under KV cache pressure

On an RTX 5080, patch 0001 completed every request stock completed at all three KV cache sizes.
At 1,024 tokens it also completed 56 requests for which stock returned HTTP 500 with
`Context size has been exceeded.` Fifteen of the same scheduled arrivals succeeded only on the patch in both
sessions. The two sessions repeated the same 172 arrivals. [Paired requests](pairs.jsonl) · [Summary](summary.json)

| Shared KV tokens | Session | Both succeeded | Only stock succeeded | Only 0001 succeeded | Neither succeeded | Same top candidate among joint successes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 1 | 172 | 0 | 0 | 0 | 172/172 |
| 32,768 | 2 | 172 | 0 | 0 | 0 | 172/172 |
| 4,096 | 1 | 172 | 0 | 0 | 0 | 172/172 |
| 4,096 | 2 | 172 | 0 | 0 | 0 | 172/172 |
| 1,024 | 1 | 138 | 0 | 34 | 0 | 137/138 |
| 1,024 | 2 | 150 | 0 | 22 | 0 | 149/150 |

At 4,096 tokens, neither build logged an allocation retry. The follow-up at 1,024 tokens kept the workload fixed
and put both builds under observable KV pressure. Stock logged 1,161 and 1,041 retries in sessions 1 and 2.
Patch 0001 logged 253 and 296. These are server messages over each run, including warm-up. One request can trigger
multiple retries. [Server logs and request traces](traces.tar.gz)

The two top-candidate changes were the same eight-document arrival in both sessions. At 1,024 tokens stock ranked
candidate index 3 first and the patch ranked index 4 first. Both winning scores were below 0.0002. The comparison
uses the highest returned score, with candidate order breaking ties. [Candidate scores](traces.tar.gz)

## What was measured

Both Linux binaries report llama.cpp `4663f9ca8a97c525ba3d248711fa2b52050920ec`. The patched build uses the
[standalone 0001 diff](../../upstream/0001-server-rerank-shared-prefix.patch). The model is Qwen3-Reranker-0.6B
Q8_0, with 32 slots, unified F16 KV and CUDA flash attention. Both servers reduced the requested batch size
from 8,192 to the 2,048-token microbatch size at startup. Each run started a fresh server and got the same
excluded three-second warm-up. For each cache size, stock ran first in session 1 and second in session 2.
The settings files in the archive record both binary hashes, model and workload hashes, flags and driver.

The 20-second schedule mixes 140 eight-document requests and 32 thirty-two-document requests drawn from 20 held-out
ToolRet queries. Each arrival has an ordinal, scheduled time, query ID, candidate count and a digest of the query
and ordered document texts. All 12 measured traces use the same schedule. An HTTP 200 counts as a success only
after the client verifies a unique result for every candidate index and a finite score between zero and one.
The raw traces retain scores, errors, dispatch times and completion times. [Load generator](../../scripts/graph_mixed_load.py)

## Verify the saved requests on CPU

Run from the repository root on Linux or WSL2 with Python 3.10 or newer. Both comparisons are byte-for-byte.

```sh
(
    set -eu
    mkdir -p runs
    replay=$(mktemp -d runs/prefix-replay.XXXXXX)
    tar -xzf results/prefix-capacity/traces.tar.gz -C "$replay"
    python3 -B scripts/prefix_capacity_summary.py "$replay" "$replay/computed"
    cmp results/prefix-capacity/pairs.jsonl "$replay/computed/pairs.jsonl"
    cmp results/prefix-capacity/summary.json "$replay/computed/summary.json"
    echo 'All 1,032 pairs and the summary match.'
)
```

## Repeat on a GPU

Use the CUDA build prerequisites, 0.6B GGUF and ToolRet preparation in the [repository instructions](../../README.md#try-it).
From the repository root, create fresh build directories for the standalone base and patch.

```sh
mkdir -p runs
git clone https://github.com/ggml-org/llama.cpp runs/prefix-stock
git -C runs/prefix-stock checkout 4663f9ca8a97c525ba3d248711fa2b52050920ec
git -C runs/prefix-stock worktree add --detach "$PWD/runs/prefix-p0001" HEAD
git -C runs/prefix-p0001 apply "$PWD/upstream/0001-server-rerank-shared-prefix.patch"
export CMAKE_ARGS="-DLLAMA_USE_PREBUILT_UI=OFF -DBUILD_SHARED_LIBS=OFF"
bash scripts/build.sh runs/prefix-stock llama-server
bash scripts/build.sh runs/prefix-p0001 llama-server
export MODEL="$PWD/models/qwen3-reranker-0.6b-q8_0.gguf" CASES="$PWD/data/cases.jsonl"
export STOCK_SERVER="$PWD/runs/prefix-stock/build/bin/llama-server"
export PREFIX_SERVER="$PWD/runs/prefix-p0001/build/bin/llama-server"
capture=$(mktemp -d runs/prefix-live.XXXXXX)
bash scripts/prefix_capacity_ab.sh "$capture/main" main
bash scripts/prefix_capacity_ab.sh "$capture/tight" tight
python3 -B scripts/prefix_capacity_summary.py "$capture" "$capture/computed"
```

The schedule fixes arrivals and payloads. GPU execution and slot assignment can vary between live runs.
