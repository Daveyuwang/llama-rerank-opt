#!/usr/bin/env bash
# Compare mixed load with four patches (A), five without padding (B), and five with padding (C).
# Export MODEL, CASES, FOUR_PATCH_SERVER and FIVE_PATCH_SERVER, then pass a fresh output directory on WSL ext4.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
: "${MODEL:?}" "${CASES:?}" "${FOUR_PATCH_SERVER:?}" "${FIVE_PATCH_SERVER:?}"
out=${1:?usage: graph_mixed_ab.sh FRESH_DIRECTORY}
mkdir "$out"
export SERVER_ARGS="-np 32 -kvu -b 8192 -ub 2048" GGML_CUDA_GRAPH_CACHE_SIZE=64
unset GGML_CUDA_DISABLE_GRAPHS GGML_CUDA_GRAPH_DEBUG
source "$repo/scripts/server.sh"
trap stop_server EXIT
orders=(ABC BCA CAB)
{
    echo "seconds=75 warmup_seconds=8 small_rates=30,40 large_rate=2 orders=${orders[*]}"
    echo "server_args=$SERVER_ARGS model=$MODEL cases=$CASES graph_cache_size=$GGML_CUDA_GRAPH_CACHE_SIZE"
    sha256sum "$FOUR_PATCH_SERVER" "$FIVE_PATCH_SERVER" "$CASES"
    "$FOUR_PATCH_SERVER" --version
    "$FIVE_PATCH_SERVER" --version
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
} > "$out/settings.txt" 2>&1

for index in "${!orders[@]}"; do
    order=${orders[index]}
    session=$((index + 1))
    rates=(30 40)
    if ((session == 2)); then rates=(40 30); fi
    for ((j=0; j<${#order}; ++j)); do
        arm=${order:j:1}
        case "$arm" in
            A) server=$FOUR_PATCH_SERVER; export LLAMA_RERANK_GRAPH_BUCKETS=0 ;;
            B) server=$FIVE_PATCH_SERVER; export LLAMA_RERANK_GRAPH_BUCKETS=0 ;;
            C) server=$FIVE_PATCH_SERVER; export LLAMA_RERANK_GRAPH_BUCKETS=1 ;;
        esac
        prefix="$out/$arm-s$session"
        start_server "$server" "$prefix.server.log" "${bench_args[@]}"
        for rate in "${rates[@]}"; do
            echo "$(date -u +%FT%TZ) session=$session arm=$arm rate8=$rate"
            client=(python3 -B "$repo/scripts/graph_mixed_load.py" --cases "$CASES" --port "$PORT" --rate8 "$rate")
            "${client[@]}" --seed "$((90000 + index))" --seconds 8 --out "$prefix-r$rate.warmup.jsonl"
            "${client[@]}" --seed "$((index * 10000))" --seconds 75 --out "$prefix-r$rate.jsonl"
        done
        stop_server
    done
done
