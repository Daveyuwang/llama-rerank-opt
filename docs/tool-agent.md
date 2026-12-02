# Choosing and executing local tools

A local Qwen3-8B planner answers questions about an editing project by calling one of 32 read-only SQLite tools.
For “At how many frames per second was Spice stalls recorded?”, the planner needs to choose `clip_fps`, pass
`{"title":"Spice stalls"}`, and return the value read from the library, `60`.

## Results on the RTX 5080

**For a deployment that already reranks tools, use the patched server.** This benchmark measured the five-patch build
(`0001` to `0004` plus the cache and the padding, which were one patch `0005` before they became `0005` and the
optional `0007`); `0006` was not measured here. With the planner cache warm, switching from stock to five patches cut
tool-selection P95 by 67.9 ms and instruction-to-result P95 by 61.3 ms (16.3%). Both rerankers completed 15 of the 16
distinct tasks correctly in all four repetitions. Full-path P95 fell from 359.0 to 314.3 ms in the first session and
from 384.7 to 317.8 ms in the reverse-order session. [Cache-on summary](../results/tool-agent/cache-on.json)

| Planner cache | Tools offered | Correct / attempts | Select P95 (ms) | Total P50 (ms) | Total P95 (ms) | Mean cached / prompt tokens | Board peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| On | All 32 | 56 / 64 | 0.0 | 182.8 | 553.0 | 2364 / 2383 | 7,462 |
| On | Stock top 4 | 60 / 64 | 106.3 | 321.2 | 375.6 | 221 / 401 | 12,187 |
| On | Five-patch top 4 | 60 / 64 | 38.4 | 273.3 | 314.3 | 221 / 401 | 12,191 |
| Off | All 32 | 56 / 64 | 0.0 | 455.1 | 826.2 | 0 / 2383 | 7,462 |
| Off | Stock top 4 | 60 / 64 | 110.3 | 350.4 | 397.8 | 0 / 401 | 12,189 |
| Off | Five-patch top 4 | 60 / 64 | 38.5 | 299.0 | 332.1 | 0 / 401 | 12,193 |

All 192 cache-off attempts reported zero reused tokens. Disabling the cache changed which policy had the fastest
median. The five-patch shortlist led at 299.0 ms with caching off, while the full menu led at 182.8 ms with caching
on. The stock-to-patched P95 reduction also appeared with caching off, from 397.8 to 332.1 ms pooled.
[Cache-off summary](../results/tool-agent/cache-off.json) · [Cache-off requests and memory samples](../results/tool-agent/cache-off.tar.gz)

**Adding a reranker trades median latency and memory for a lower tail and one more correct task.** The direct
planner reused 99.2% of prompt tokens with the fixed menu. It delivered the lowest median at 182.8 ms, 90.6 ms
faster than five-patch selection. Its four slowest calls were all correct executions of the Vendor portrait speaker
lookup. Each generated 72 tokens with the full menu and 22 with either shortlist. On the 56 attempts that both
direct and five-patch selection answered correctly, P95 was 558.9 versus 308.1 ms. [Cache-on requests](../results/tool-agent/cache-on.tar.gz)

The shortlists' 221 of 401 cached tokens average two different rounds. In the first measured round of each session,
every instruction is new to that planner, and both shortlists reused 67.8 tokens per request on average (16.9%).
The second round repeats the same instructions, and the planner's prompt cache restored 93.3% of the prompt tokens.
The full menu reused 99.2% in both rounds. On the first round alone, P50 was 296.0 ms for five-patch selection and
183.7 ms for the full menu.

All three policies offered the intended tool on every attempt. For the loudest clip in Ridge, both shortlists led
the planner to select `project_loudest` and return `Summit notes`. The full menu led it to call `camera_loudest`
with `Ridge` as a camera. All three missed the highest-rated shot in Harbor, treating the project name as a camera.
The two rerankers produced identical calls, arguments and SQL results on every paired attempt. Their ordered menus
matched on 48 of 64 attempts. [Task and tool definitions](../scripts/media_catalog.py) · [Recorded calls](../results/tool-agent/cache-on.tar.gz)

In both cache-on sessions, whole-board memory was 1,205 MiB before model loading and 7,406 MiB with the planner
ready. Loading the five-patch reranker alongside it brought resident usage to 12,125 MiB. The sampled peak was
4,729 MiB (4.62 GiB) above the planner-only peak and 4 MiB above the stock two-model peak.
[GPU samples and launch settings](../results/tool-agent/cache-on.tar.gz)

## Workload

The fixture has eleven clips in three projects. Some tools look up one clip's metadata. Others aggregate by project,
speaker or camera. The scopes matter: the loudest clip featuring a speaker can differ from the loudest clip in the
project. Sixteen English instructions have independently specified tool names, arguments and answers.

The planner receives the user's instruction and a menu of JSON function schemas. It generates the call and its
argument. The dispatcher accepts a single offered tool, binds the argument to a read-only SQL query, and returns
the result. A task passes when the tool, argument (case-insensitive) and returned values all match the answer key.
Each recorded request includes the menu, generated call, result and timing. The planner sees neither the answer
key nor the database rows. [Tools, fixture and tasks](../scripts/media_catalog.py)

| Policy | Tools offered to the planner |
| --- | --- |
| Direct | All 32, in a fixed alphabetical order |
| Lexical (optional control) | Four with the largest Jaccard word overlap between the instruction and tool name and description |
| Stock reranker | Four highest-scoring schemas from the original llama.cpp reranker |
| Patched reranker | The same four-tool selection procedure with the five-patch build (padding on) |

The original llama.cpp server runs the planner for all four policies. The planner uses temperature zero, seed 48,
one slot, an 8192-token context and reasoning off. The two rerankers score all 32 serialized schemas with
Qwen3-Reranker-0.6B Q8_0 and the repository's standard 32-slot unified-KV configuration. Both models run on the same
RTX 5080 under WSL2. The planner is Qwen3-8B Q4_K_M, Ollama GGUF model layer
`sha256:a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f`.

Two sessions run direct, stock and five-patch selection in opposite orders. Each policy starts a fresh planner
and receives one excluded warm-up and two measured rounds per session. Every policy sees the same shuffled
order of tasks for a given session and round. Each set of 64
requests thus covers 16 distinct instructions four times. Total latency runs from receipt of the instruction in
the local client to the SQL result or tool-call failure, including both local HTTP calls for the reranked paths.
It excludes model startup and ends before any natural-language rendering of the answer. P95 is the nearest-rank
percentile over all measured attempts, including failures.

The cache switch applies to both the planner startup flags and its HTTP requests. Each request records the
planner's actual cached-token count. Direct selection keeps the full tool menu in a fixed order. Reranking
changes the menu with each instruction. Prompt reuse therefore depends on the selection policy even with
identical cache settings. The five-patch reranker uses CUDA Graph padding.

For each policy and session, the runner reads whole-board GPU memory before loading either model, after loading the
planner, and when the serving configuration is ready. It then samples GPU memory at a requested 100 ms interval
during the excluded warm-up and measured tasks. Peak memory is the highest sample in that interval, including
desktop GPU usage. [Benchmark runner](../scripts/tool_agent_ab.sh)

## Reproduce

Build both servers and obtain the reranker as in the [repository README](../README.md#try-it), but build the patched
server with the padding of the recorded five-patch build:
`scripts/apply_patches.sh llama.cpp patches/*.patch patches/optional/0007-server-rerank-graph-buckets.patch`. That
build also has 0006's key fix, which the recorded runs lacked; `GGML_CUDA_GRAPH_CACHE_SIZE=64` below restores their
cache cap. Set `PLANNER_MODEL` to a local copy of the planner GGUF. Each output directory must be new. `ROUNDS=1`
runs a shorter comparison.

```sh
export MODEL=models/qwen3-reranker-0.6b-q8_0.gguf
export PLANNER_MODEL=/path/to/qwen3-8b-q4_k_m.gguf
export INCLUDE_LEXICAL=0 MEASURE_VRAM=1 LLAMA_RERANK_GRAPH_BUCKETS=1 GGML_CUDA_GRAPH_CACHE_SIZE=64
stock=llama.cpp-stock/build/bin/llama-server
patched=llama.cpp/build/bin/llama-server
PLANNER_CACHE=1 bash scripts/tool_agent_ab.sh runs/agent-cache "$stock" "$patched"
PLANNER_CACHE=0 bash scripts/tool_agent_ab.sh runs/agent-no-cache "$stock" "$patched"
```

The [CPU replay instructions](../README.md#replay-the-tool-agent-results-on-cpu) regenerate both cache settings
from the archived requests and GPU samples and check the full summaries against the recorded results.

For an interactive request, start the two servers in separate terminals and run the client from the repository root.

```sh
# Terminal 1
llama.cpp-stock/build/bin/llama-server -m "$PLANNER_MODEL" -ngl 99 -c 8192 -np 1 --jinja --reasoning off --port 8091
# Terminal 2
llama.cpp/build/bin/llama-server -m "$MODEL" --reranking -ngl 99 -fa on -c 32768 -np 32 -kvu -b 8192 -ub 2048 --port 8090
# Terminal 3
python3 scripts/tool_agent.py "At how many frames per second was Spice stalls recorded?"
```
