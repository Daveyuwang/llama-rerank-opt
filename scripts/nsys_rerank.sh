#!/usr/bin/env bash
# Capture Nsight Systems traces and matched no-profiler timings for llama.cpp (Q8_0) and vLLM (bf16)
# across fixed-shape N=1, alternating N=1, dev N=1, cold N=32, and hot-repeat N=32.
# Usage: scripts/nsys_rerank.sh [TRACE_DIR] [RESULTS_DIR]
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
trace_dir=${1:-$HOME/rerank-profile/nsys}
res_dir=${2:-$repo/results/profile}
mkdir -p "$trace_dir" "$res_dir"

NSYS=${NSYS:-/home/yuw/rerank-toolchain/nsys/opt/nvidia/nsight-systems/2026.6.1/target-linux-x64/nsys}
VLLM=${VLLM:-/home/yuw/vllm-env/bin/vllm}
LLAMA=${LLAMA:-/home/yuw/rerank-final/all/build/bin/llama-server}
MODEL_GGUF=${MODEL_GGUF:-/home/yuw/rerank-build/models/qwen3-reranker-0.6b-q8_0.gguf}
MODEL_HF=${MODEL_HF:-/home/yuw/hf-models/Qwen3-Reranker-0.6B}
CASES=${CASES:-/mnt/d/Projects/rerank-spike/data/cases.jsonl}
PORT=${PORT:-8092}

export LD_LIBRARY_PATH="/home/yuw/rerank-toolchain/env/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

run_client() {
    local mode=$1 port=$2 out_jsonl=$3 sleep_s=$4
    python3 - "$CASES" "$mode" "$port" "$out_jsonl" "$sleep_s" <<'PY'
import http.client, json, statistics, sys, time
from collections import defaultdict

QWEN3_TEMPLATE = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
                  'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
                  '<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n'
                  '<Query>: {query}\n<Document>: {document}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
head, tail = QWEN3_TEMPLATE.split("{document}")

cases = [json.loads(l) for l in open(sys.argv[1])]
dev_meta = [c for c in cases if c["domain"] == "metatool"][0::2]
dev_api  = [c for c in cases if c["domain"] == "apibank"][0::2]
mode, port, out_path, sleep_s = sys.argv[2], int(sys.argv[3]), sys.argv[4], float(sys.argv[5])
use_tpl = (mode == "vllm")

conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
rows = []

def req(phase, idx, query, docs):
    q = head.replace("{query}", query) if use_tpl else query
    ds = [d + tail for d in docs] if use_tpl else docs
    t0 = time.perf_counter()
    body = json.dumps({"query": q, "documents": ds, "top_n": len(ds)}).encode()
    conn.request("POST", "/v1/rerank", body=body, headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    raw = r.read()
    ms = (time.perf_counter() - t0) * 1000
    d = json.loads(raw)
    u = d.get("usage", {})
    ptok = u.get("prompt_tokens", u.get("total_tokens", -1))
    rows.append(dict(phase=phase, idx=idx, n=len(docs), prompt_tokens=ptok, ms=round(ms, 3)))
    if sleep_s > 0:
        time.sleep(sleep_s)

base_doc = "tool description " + "alpha beta gamma delta " * 25
short_doc = "short tool " + "word " * 15
long_doc  = "long tool " + "word " * 120

for i in range(2):
    req("warmup", i, f"warmup q {100+i}", [f"{base_doc} w {200+i}"])
for i in range(8):
    req("n1_fixed", i, f"find tool query {1000+i}", [f"{base_doc} item {2000+i}"])
for i in range(8):
    doc = short_doc if i % 2 == 0 else long_doc
    req("n1_alt", i, f"query alt {3000+i}", [f"{doc} {4000+i}"])
for i in range(5):
    c = dev_meta[i]
    req("n1_dev_meta", i, c["query"], [c["candidates"][c["orders"]["1"][0]]["text"]])
for i in range(5):
    c = dev_api[i]
    req("n1_dev_api", i, c["query"], [c["candidates"][c["orders"]["1"][0]]["text"]])
for i in range(3):
    c = dev_meta[i]
    req("n32_meta_cold", i, f"[cold{i}] " + c["query"], [c["candidates"][k]["text"] for k in c["orders"]["32"]])
for i in range(3):
    c = dev_api[i]
    req("n32_api_cold", i, f"[cold{i}] " + c["query"], [c["candidates"][k]["text"] for k in c["orders"]["32"]])
# Hot repeat of n32_api_cold#00 (same query + same docs -> tests cross-request APC)
c = dev_api[0]
req("n32_api_hot", 0, "[cold0] " + c["query"], [c["candidates"][k]["text"] for k in c["orders"]["32"]])

conn.close()
with open(out_path, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

by_p = defaultdict(list)
for r in rows:
    by_p[r["phase"]].append(r["ms"])
for p, vals in by_p.items():
    ss = vals[2:] if p == "n1_fixed" and len(vals) > 2 else vals
    s = sorted(ss)
    p50 = statistics.median(s)
    p95 = s[int(0.95 * (len(s) - 1))]
    print(f"  {p:15s} n={len(s):2d} p50={p50:6.2f} p95={p95:6.2f} min={s[0]:6.2f} max={s[-1]:6.2f}")
PY
}

wait_health() {
    local pid=$1 log=$2
    for _ in $(seq 1 480); do
        kill -0 "$pid" 2>/dev/null || { echo "server exited! see $log" >&2; tail -n 20 "$log" >&2; return 1; }
        curl -fs "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && return 0
        sleep 0.5
    done
    echo "server timeout! see $log" >&2
    return 1
}

run_llama() {
    local tag=$1 use_nsys=$2 extra_env=$3
    echo "=== llama.cpp: $tag (nsys=$use_nsys, env='$extra_env') ==="
    local log="$trace_dir/${tag}.server.log"
    local jsonl="$res_dir/${tag}.client.jsonl"
    rm -f "$log" "$jsonl"
    local cmd=("$LLAMA" -m "$MODEL_GGUF" --reranking -ngl 99 --fit off -fa on -c 32768 -ctk f16 -ctv f16
               --host 127.0.0.1 --port "$PORT" --metrics -np 32 -kvu -b 8192 -ub 2048)
    if [ "$use_nsys" = "1" ]; then
        rm -f "$trace_dir/${tag}.nsys-rep" "$trace_dir/${tag}.sqlite"
        env $extra_env "$NSYS" profile --force-overwrite=true -o "$trace_dir/$tag" \
            --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-graph-trace=node \
            "${cmd[@]}" > "$log" 2>&1 &
    else
        env $extra_env "${cmd[@]}" > "$log" 2>&1 &
    fi
    local pid=$!
    wait_health "$pid" "$log"
    run_client "llama" "$PORT" "$jsonl" "$( [ "$use_nsys" = "1" ] && echo 0.020 || echo 0.0 )"
    kill -INT "$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    if [ "$use_nsys" = "1" ]; then
        "$NSYS" export --force-overwrite=true --type=sqlite -o "$trace_dir/${tag}.sqlite" "$trace_dir/${tag}.nsys-rep" >/dev/null 2>&1
        python3 "$repo/scripts/nsys_analyze.py" "$trace_dir/${tag}.sqlite" \
            --client "$jsonl" --gap-ms 12.0 --min-kernels 30 \
            --json-out "$res_dir/${tag}.nsys.json" > "$res_dir/${tag}.nsys.txt"
        tail -n 12 "$res_dir/${tag}.nsys.txt"
    fi
}

run_vllm() {
    local tag=$1 use_nsys=$2
    shift 2
    echo "=== vLLM: $tag (nsys=$use_nsys, args='$*') ==="
    local log="$trace_dir/${tag}.server.log"
    local jsonl="$res_dir/${tag}.client.jsonl"
    rm -f "$log" "$jsonl"
    local cmd=("$VLLM" serve "$MODEL_HF" --served-model-name reranker --host 127.0.0.1 --port "$PORT"
               --hf-overrides '{"architectures": ["Qwen3ForSequenceClassification"], "classifier_from_token": ["no", "yes"], "is_original_qwen3_reranker": true}'
               --max-model-len 8192 --gpu-memory-utilization 0.8 "$@")
    if [ "$use_nsys" = "1" ]; then
        rm -f "$trace_dir/${tag}.nsys-rep" "$trace_dir/${tag}.sqlite"
        VLLM_ENABLE_V1_MULTIPROCESSING=0 "$NSYS" profile --force-overwrite=true -o "$trace_dir/$tag" \
            --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
            --trace-fork-before-exec=true --cuda-graph-trace=node --cuda-flush-interval=1000 \
            "${cmd[@]}" > "$log" 2>&1 &
    else
        "${cmd[@]}" > "$log" 2>&1 &
    fi
    local pid=$!
    wait_health "$pid" "$log"
    run_client "vllm" "$PORT" "$jsonl" "$( [ "$use_nsys" = "1" ] && echo 0.025 || echo 0.0 )"
    [ "$use_nsys" = "1" ] && sleep 1.5
    kill -TERM "$pid" 2>/dev/null || kill -INT "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    if [ "$use_nsys" = "1" ]; then
        "$NSYS" export --force-overwrite=true --type=sqlite -o "$trace_dir/${tag}.sqlite" "$trace_dir/${tag}.nsys-rep" >/dev/null 2>&1
        python3 "$repo/scripts/nsys_analyze.py" "$trace_dir/${tag}.sqlite" \
            --client "$jsonl" --gap-ms 12.0 --min-kernels 20 \
            --json-out "$res_dir/${tag}.nsys.json" > "$res_dir/${tag}.nsys.txt"
        tail -n 12 "$res_dir/${tag}.nsys.txt"
    fi
}

ONLY=${ONLY:-all}
if [ "$ONLY" = "all" ] || [ "$ONLY" = "noprof" ]; then
    run_llama "noprof_llama_graph_on"  0 ""
    run_llama "noprof_llama_graph_off" 0 "GGML_CUDA_DISABLE_GRAPHS=1"
    run_vllm  "noprof_vllm_apc_on_graph"  0
    run_vllm  "noprof_vllm_apc_off_graph" 0 --no-enable-prefix-caching
    run_vllm  "noprof_vllm_apc_off_eager" 0 --no-enable-prefix-caching --enforce-eager
fi
if [ "$ONLY" = "all" ] || [ "$ONLY" = "llama_nsys" ]; then
    run_llama "nsys_llama_graph_on" 1 ""
fi
if [ "$ONLY" = "all" ] || [ "$ONLY" = "vllm_nsys" ]; then
    run_vllm  "nsys_vllm_apc_on_graph"  1
    run_vllm  "nsys_vllm_apc_off_graph" 1 --no-enable-prefix-caching
    run_vllm  "nsys_vllm_apc_off_eager" 1 --no-enable-prefix-caching --enforce-eager
fi
