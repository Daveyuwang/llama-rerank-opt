#!/usr/bin/env bash
# Compare mixed load with four patches (A) and FIVE_PATCH_SERVER with padding off (B) and on (C).
# Export MODEL, CASES, FOUR_PATCH_SERVER and FIVE_PATCH_SERVER, then pass a fresh output directory on WSL ext4.
# NGL, FA, CTX, CTK and CTV replace the common llama-server flags, see server.sh.
# FIVE_PATCH_SERVER is a build with the padding, 0001 to 0007; the padding-off arm runs it with
# LLAMA_RERANK_GRAPH_BUCKETS=0. GGML_CUDA_GRAPH_CACHE_SIZE caps its CUDA graph cache, 64 by default.
# Recorded runs (results/graph-mixed-load/): runs.tar.gz used the five-patch build and runs-0006.tar.gz graph6, both
# with a cap of 64; runs-0006-nocap.tar.gz used graph7 with GGML_CUDA_GRAPH_CACHE_SIZE=0.
# With 0006, 0 lifts the cap, which is its default; with 0005 alone, 0 means a cap of 1. Four patches ignore it.
# Needs a CUDA build with CUDA graphs and every layer on the GPU: on Metal or a CPU build 0005 to 0007 are inactive and
# all arms run the same code, and the 0007 guard turns the padding off with a partial offload or -nkvo (docs/edge.md).
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
: "${MODEL:?}" "${CASES:?}" "${FOUR_PATCH_SERVER:?}" "${FIVE_PATCH_SERVER:?}"
out=${1:?usage: graph_mixed_ab.sh FRESH_DIRECTORY}
mkdir "$out"
export SERVER_ARGS="-np 32 -kvu -b 8192 -ub 2048" GGML_CUDA_GRAPH_CACHE_SIZE=${GGML_CUDA_GRAPH_CACHE_SIZE:-64}
unset GGML_CUDA_DISABLE_GRAPHS GGML_CUDA_GRAPH_DEBUG
source "$repo/scripts/server.sh"
trap stop_server EXIT
orders=(ABC BCA CAB)
{
    echo "seconds=75 warmup_seconds=8 small_rates=30,40 large_rate=2 orders=${orders[*]}"
    echo "server_args=$SERVER_ARGS model=$MODEL cases=$CASES graph_cache_size=$GGML_CUDA_GRAPH_CACHE_SIZE"
    if [ -n "${NGL:-}${FA:-}${CTX:-}${CTK:-}${CTV:-}" ]; then echo "common_args=${common_args[*]}"; fi
    server_sha256 "$FOUR_PATCH_SERVER" "$FIVE_PATCH_SERVER"
    sha256 "$CASES"
    "$FOUR_PATCH_SERVER" --version
    "$FIVE_PATCH_SERVER" --version
    host_info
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
