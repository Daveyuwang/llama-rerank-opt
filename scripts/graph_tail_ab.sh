#!/usr/bin/env bash
# Run the balanced padding experiment on one GPU. Use a fresh ext4 output directory.
# MODEL, CASES, FOUR_PATCH_SERVER and FIVE_PATCH_SERVER must name local files. NGL, FA, CTX, CTK and CTV replace the
# common llama-server flags, see server.sh.
# FIVE_PATCH_SERVER is a build with the padding, 0001 to 0007; the padding-off arm runs it with
# LLAMA_RERANK_GRAPH_BUCKETS=0. GGML_CUDA_GRAPH_CACHE_SIZE caps its CUDA graph cache, 64 by default.
# Recorded runs (results/graph-tail/): dev and holdout used the five-patch build and dev-0006 used graph6, both with a
# cap of 64; dev-0006-nocap and dev-4b-0006 used graph7 with GGML_CUDA_GRAPH_CACHE_SIZE=0.
# With 0006, 0 lifts the cap, which is its default; with 0005 alone, 0 means a cap of 1. Four patches ignore it.
# Needs a CUDA build with CUDA graphs and every layer on the GPU: on Metal or a CPU build 0005 to 0007 are inactive and
# all arms run the same code, and the 0007 guard turns the padding off with a partial offload or -nkvo (docs/edge.md).
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=platform.sh
. "$repo/scripts/platform.sh"
phase=${1:?usage: graph_tail_ab.sh dev|dev-n8|holdout OUT}
out=${2:?supply a fresh output directory}
: "${MODEL:?}" "${CASES:?}" "${FOUR_PATCH_SERVER:?}" "${FIVE_PATCH_SERVER:?}"
case "$phase" in
    dev)     partition=dev;     sizes="1 8 32"; orders=(ABC CBA BCA ACB CAB BAC) ;;
    dev-n8)  partition=dev;     sizes=8;        orders=(BC CB) ;;
    holdout) partition=holdout; sizes="1 8 32"; orders=(AC CA AC CA) ;;
    *) echo "unknown phase: $phase" >&2; exit 2 ;;
esac

mkdir "$out"
unset GGML_CUDA_DISABLE_GRAPHS GGML_CUDA_GRAPH_DEBUG
export SIZES="$sizes" GGML_CUDA_GRAPH_CACHE_SIZE=${GGML_CUDA_GRAPH_CACHE_SIZE:-64}
export SERVER_ARGS="-np 32 -kvu -b 8192 -ub 2048"
{
    echo "partition=$partition sizes=$sizes measured_rounds=10 orders=${orders[*]}"
    echo "server_args=$SERVER_ARGS graph_cache_size=$GGML_CUDA_GRAPH_CACHE_SIZE"
    if [ -n "${NGL:-}${FA:-}${CTX:-}${CTK:-}${CTV:-}" ]; then
        (. "$repo/scripts/server.sh" && echo "common_args=${common_args[*]}")
    fi
    echo "MODEL=$MODEL CASES=$CASES"
    for binary in "$FOUR_PATCH_SERVER" "$FIVE_PATCH_SERVER"; do
        server_sha256 "$binary"
        "$binary" --version
    done
    host_info
} > "$out/settings.txt" 2>&1

for index in "${!orders[@]}"; do
    order=${orders[index]}
    for ((i=0; i<${#order}; ++i)); do
        arm=${order:i:1}
        case "$arm" in
            A) binary=$FOUR_PATCH_SERVER; buckets=0 ;;
            B) binary=$FIVE_PATCH_SERVER; buckets=0 ;;
            C) binary=$FIVE_PATCH_SERVER; buckets=1 ;;
        esac
        run="$out/$arm-s$((index + 1))"
        echo "$(date -u +%FT%TZ) start $phase $arm session $((index + 1))"
        LLAMA_RERANK_GRAPH_BUCKETS=$buckets bash "$repo/scripts/bench_server.sh" \
            "$binary" "$run.jsonl" 10 "$partition" > "$run.summary.txt" 2>&1
        echo "$(date -u +%FT%TZ) finished $run"
    done
done
