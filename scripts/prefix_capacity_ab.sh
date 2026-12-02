#!/usr/bin/env bash
# Stock against standalone patch 0001 under KV cache pressure: both llama-server builds run the same seeded mixed
# open-loop schedule at each cache size of the phase, in two sessions of opposite order. prefix_capacity_summary.py
# pairs the runs of the main and tight phases.
# usage: scripts/prefix_capacity_ab.sh NEW_DIRECTORY [main|tight]
# MODEL, CASES, STOCK_SERVER and PREFIX_SERVER must name local files. BASE is the llama.cpp commit of both builds
# (default 4663f9ca8a97c525ba3d248711fa2b52050920ec) and PREFIX_PATCH the patch of PREFIX_SERVER (default
# upstream/0001-server-rerank-shared-prefix.patch; give the summary the same file with --patch); settings.txt records
# both. NGL, FA, CTK and CTV replace -ngl 99, -fa on, -ctk f16 and -ctv f16 as in server.sh; the phase sets -c.
# macOS: scripts/build.sh builds Metal (BACKEND=metal); server.sh says why NGL=0 on it is not a clean CPU arm.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
: "${MODEL:?}" "${CASES:?}" "${STOCK_SERVER:?}" "${PREFIX_SERVER:?}"
base=${BASE:-4663f9ca8a97c525ba3d248711fa2b52050920ec}
patch=${PREFIX_PATCH:-$repo/upstream/0001-server-rerank-shared-prefix.patch}
out=${1:?usage: prefix_capacity_ab.sh NEW_DIRECTORY [main|tight]}
phase=${2:-main}
case "$phase" in
    main) first=(normal pressure); reverse=(pressure normal); sizes=normal:32768,pressure:4096 ;;
    tight) first=(tight); reverse=(tight); sizes=tight:1024 ;;
    *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac
mkdir "$out"
source "$repo/scripts/server.sh"
trap stop_server EXIT

flags=(--reranking -ngl "${NGL:-99}" --fit off -fa "${FA:-on}" -ctk "${CTK:-f16}" -ctv "${CTV:-f16}"
       -np 32 -kvu -b 8192 -ub 2048)
client=(python3 -B "$repo/scripts/graph_mixed_load.py" --cases "$CASES" --port "$PORT" --rate8 8)
{
    echo "base=$base"
    echo "capacity_tokens=$sizes"
    echo "seconds=20 rates=8,2 seed=48 warmup_seconds=3 warmup_seed=49"
    echo "flags=${flags[*]}"
    server_sha256 "$STOCK_SERVER" "$PREFIX_SERVER"
    sha256 "$MODEL" "$CASES" "$patch"
    "$STOCK_SERVER" --version
    "$PREFIX_SERVER" --version
    host_info
    uptime
    ncpu
} > "$out/settings.txt" 2>&1
"${client[@]}" --seconds 20 --seed 48 --schedule-only --out "$out/schedule.jsonl"
for session in 1 2; do
    capacities=("${first[@]}")
    builds=(stock p0001)
    if [[ $session == 2 ]]; then
        capacities=("${reverse[@]}")
        builds=(p0001 stock)
    fi
    for capacity in "${capacities[@]}"; do
        ctx=32768
        case "$capacity" in pressure) ctx=4096 ;; tight) ctx=1024 ;; esac
        for build in "${builds[@]}"; do
            bin=$STOCK_SERVER
            if [[ $build == p0001 ]]; then bin=$PREFIX_SERVER; fi
            name="$capacity-s$session-$build"
            echo "$name" | tee -a "$out/order.txt"
            start_cmd "$out/$name.log" "$bin" -m "$MODEL" "${flags[@]}" -c "$ctx" --host 127.0.0.1 --port "$PORT"
            "${client[@]}" --seconds 3 --seed 49 --out "$out/$name.warmup.jsonl"
            "${client[@]}" --seconds 20 --seed 48 --record-scores --out "$out/$name.jsonl"
            stop_server
        done
    done
done
