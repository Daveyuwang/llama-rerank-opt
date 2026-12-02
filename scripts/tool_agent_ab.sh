#!/usr/bin/env bash
# PLANNER_MODEL=chat.gguf MODEL=reranker.gguf bash scripts/tool_agent_ab.sh OUT STOCK_BIN PATCHED_BIN
# NGL, FA, CTX, CTK and CTV replace the common flags of the reranker, see server.sh; the planner keeps -ngl 99.
# MEASURE_VRAM=1 samples GPU memory with nvidia-smi and works only on NVIDIA hosts.
# macOS: scripts/build.sh builds Metal (BACKEND=metal); server.sh says why NGL=0 on it is not a clean CPU arm.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?provide a new output directory}
stock=${2:?provide the stock llama-server binary}
patched=${3:?provide the patched llama-server binary}
: "${MODEL:?set MODEL to the reranker GGUF}" "${PLANNER_MODEL:?set PLANNER_MODEL to the tool-calling GGUF}"
source "$repo/scripts/server.sh"
rank_port=$PORT
planner_port=${PLANNER_PORT:-8091}
[[ "$rank_port" != "$planner_port" ]] || { echo "use separate planner and reranker ports" >&2; exit 1; }
[[ ${MEASURE_VRAM:-0} != 1 ]] || command -v nvidia-smi > /dev/null 2>&1 ||
    { echo "MEASURE_VRAM=1 samples GPU memory with nvidia-smi, which is not installed" >&2; exit 2; }
mkdir -p "$(dirname "$out")"
mkdir "$out"
case ${PLANNER_CACHE:-0} in
    0) planner_cache_flag=--no-cache-prompt; client_cache=() ;;
    1) planner_cache_flag=--cache-prompt; client_cache=(--cache-prompt) ;;
    *) echo "PLANNER_CACHE must be 0 or 1" >&2; exit 2 ;;
esac
policies=(direct lexical stock patched)
if [[ ${INCLUDE_LEXICAL:-1} == 0 ]]; then policies=(direct stock patched); fi
sample_gpu=${MEASURE_VRAM:-0}
gpu_query=(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
{
    echo "policies=${policies[*]}"
    echo "rounds=${ROUNDS:-2}"
    echo "planner_cache=${PLANNER_CACHE:-0}"
    echo "measure_vram=$sample_gpu"
    echo "rerank_graph_buckets=${LLAMA_RERANK_GRAPH_BUCKETS:-default}"
    echo "reranker_args=${common_args[*]} ${bench_args[*]:-}"
    echo "planner_flags=-ngl 99 -c 8192 -np 1 --jinja --reasoning off $planner_cache_flag --fit off"
    echo "models=$MODEL $PLANNER_MODEL"
    server_sha256 "$stock" "$patched"
    "$stock" --version
    "$patched" --version
    if [[ $sample_gpu == 1 ]]; then
        nvidia-smi -i 0 --query-gpu=name,driver_version,memory.total --format=csv
    fi
    [[ $sample_gpu == 1 ]] || host_info
} > "$out/settings.txt" 2>&1
planner_pid=
monitor_pid=
SERVER_PID=
cleanup() {
    if [[ -n $monitor_pid ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
        monitor_pid=
    fi
    stop_server
    SERVER_PID=$planner_pid
    planner_pid=
    stop_server
}
trap cleanup EXIT
for session in 1 2; do
    for ((i=0; i<${#policies[@]}; ++i)); do
        index=$i
        if [[ $session == 2 ]]; then index=$((${#policies[@]} - 1 - i)); fi
        label=${policies[index]}
        prefix="$out/$label-s$session"
        echo "session $session: $label"
        if [[ $sample_gpu == 1 ]]; then "${gpu_query[@]}" > "$prefix.idle-mib"; fi
        PORT=$planner_port
        start_cmd "$prefix.planner.log" "$stock" -m "$PLANNER_MODEL" --host 127.0.0.1 --port "$PORT" \
            -ngl 99 -c 8192 -np 1 --jinja --reasoning off "$planner_cache_flag" --fit off
        planner_pid=$SERVER_PID
        SERVER_PID=
        if [[ $sample_gpu == 1 ]]; then "${gpu_query[@]}" > "$prefix.planner-mib"; fi
        PORT=$rank_port
        mode=$label
        if [[ $label == stock || $label == patched ]]; then
            bin=$stock
            if [[ $label == patched ]]; then bin=$patched; fi
            start_server "$bin" "$out/$label-s$session.log" ${bench_args[@]+"${bench_args[@]}"}
            mode=rerank
        fi
        if [[ $sample_gpu == 1 ]]; then
            "${gpu_query[@]}" > "$prefix.ready-mib"
            stdbuf -oL nvidia-smi -i 0 --query-gpu=timestamp,memory.used --format=csv,noheader,nounits \
                -lms 100 > "$prefix.vram.csv" &
            monitor_pid=$!
        fi
        python3 -B "$repo/scripts/tool_agent.py" ${client_cache[@]+"${client_cache[@]}"} --mode "$mode" \
            --planner-port "$planner_port" --reranker-port "$rank_port" --session "$session" --rounds "${ROUNDS:-2}" \
            --out "$out/$label-s$session.jsonl"
        cleanup
    done
done
python3 -B "$repo/scripts/tool_agent_summary.py" "$out" --json "$out/summary.json"
