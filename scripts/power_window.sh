#!/usr/bin/env bash
# Power, energy per request and peak memory of one llama-server configuration, measured as in plan section 0.4.
# First SERVER starts with -lv 4, serves one round and stops: llama.cpp then logs its buffer sizes and, at exit, its
# memory table (memory.log). That start is separate because -lv 4 also logs every request, which would add work to the
# measured window. Then SERVER starts again at the default verbosity, serves one discarded warm-up round,
# rests for SETTLE_SECONDS, and the sampler records IDLE_SECONDS of idle power. A second capture then covers
# rerank_bench.py sending requests one at a time for LOAD_SECONDS (closed loop). Before the server stops, the script
# reads its peak resident set (Linux) or peak physical footprint (macOS). power_summary.py writes power.json and exits
# with status 1, and so does this script, when a capture holds too few power samples.
# Samplers: nvidia-smi every 100 ms on GPU 0 (board power, device memory, temperature, SM clock), or on macOS
# powermetrics every 200 ms (CPU, GPU and ANE power, thermal pressure), which runs with "sudo -n": run "sudo -v"
# first, and refresh it for runs longer than the sudo timeout.
# usage: MODEL=model.gguf scripts/power_window.sh SERVER NEW_OUT_DIR
# SERVER is a llama-server binary, or a wrapper that execs it (the memory reads use its process id). SERVER_ARGS, NGL,
# CTK, CTV, CASES and PORT work as in bench_server.sh and server.sh. PARTITION (holdout) and POWER_SIZES ("32") set
# the requests; SETTLE_SECONDS (10), IDLE_SECONDS (15), LOAD_SECONDS (25) and TRIM_SECONDS (1, cut from both ends of
# the loaded window) set the window in whole seconds. LOAD_SECONDS=300 is the thermal run; BUCKET_SECONDS (10) sets
# the slices of its latency and power timeline. PM_SAMPLERS
# (cpu_power,gpu_power,thermal) sets the powermetrics samplers.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=platform.sh
. "$repo/scripts/platform.sh"
# shellcheck source=server.sh
. "$repo/scripts/server.sh"
[ $# -eq 2 ] || { echo "usage: power_window.sh SERVER NEW_OUT_DIR" >&2; exit 1; }
: "${MODEL:?set MODEL to the reranker GGUF file}"
server=$1 out=$2
cases=${CASES:-$repo/data/cases.jsonl}
read -r -a sizes <<< "${POWER_SIZES:-32}"
settle=${SETTLE_SECONDS:-10} idle=${IDLE_SECONDS:-15} load=${LOAD_SECONDS:-25}

if command -v nvidia-smi > /dev/null 2>&1; then
    sampler=nvidia-smi interval=100 ext=csv
elif [ "$(uname -s)" = Darwin ]; then
    sampler=powermetrics interval=200 ext=txt
    sudo -n true 2> /dev/null || { echo "powermetrics needs sudo: run sudo -v first" >&2; exit 1; }
else
    echo "no power sampler: power_window.sh needs nvidia-smi or macOS powermetrics" >&2
    exit 1
fi

now() { python3 -I -c 'import time; print(f"{time.time():.3f}")'; }
bench() {
    python3 -I "$repo/scripts/rerank_bench.py" run --cases "$cases" --partition "${PARTITION:-holdout}" \
        --port "$PORT" --sizes "${sizes[@]}" "$@"
}
# start_sampler FILE SECONDS: nvidia-smi runs until stop_sampler kills it; powermetrics stops by itself after SECONDS,
# since this script could only signal it through sudo.
sampler_pid=
start_sampler() {
    if [ "$sampler" = nvidia-smi ]; then
        nvidia-smi -i 0 --format=csv,noheader,nounits -lms "$interval" \
            --query-gpu=timestamp,power.draw.instant,power.draw,memory.used,temperature.gpu,clocks.sm > "$1" &
    else
        sudo -n powermetrics --samplers "${PM_SAMPLERS:-cpu_power,gpu_power,thermal}" -i "$interval" \
            -n $(($2 * 1000 / interval)) > "$1" &
    fi
    sampler_pid=$!
}
stop_sampler() {
    [ -n "$sampler_pid" ] || return 0
    if [ "$sampler" = nvidia-smi ]; then kill "$sampler_pid" 2> /dev/null || true; fi
    wait "$sampler_pid" 2> /dev/null || true
    sampler_pid=
}

mkdir "$out"
{
    echo "sampler=$sampler interval_ms=$interval partition=${PARTITION:-holdout} sizes=${sizes[*]}"
    echo "settle=$settle idle=$idle load=$load trim=${TRIM_SECONDS:-1}"
    echo "server_args=${common_args[*]} ${bench_args[*]-}"
    echo "model=$MODEL"
    server_sha256 "$server"
    sha256 "$MODEL" "$cases"
    "$server" --version
    "$server" --list-devices
    host_info
    if [ "$sampler" = nvidia-smi ]; then
        nvidia-smi -i 0 --query-gpu=pstate,power.limit,power.default_limit,clocks.max.sm --format=csv
    else
        pmset -g batt | head -n 1
        pmset -g | grep -i -E 'powermode|lowpowermode'
        pmset -g therm
    fi
} > "$out/settings.txt" 2>&1 || true

trap 'stop_sampler; stop_server' EXIT
start_server "$server" "$out/memory.log" ${bench_args[@]+"${bench_args[@]}"} -lv 4
bench --rounds 1 --out "$out/memory-round.jsonl" > /dev/null
stop_server
if [ "$sampler" = nvidia-smi ]; then
    nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits > "$out/base-mib.txt"
fi

start_server "$server" "$out/server.log" ${bench_args[@]+"${bench_args[@]}"}
bench --rounds 1 --out "$out/warmup.jsonl" > /dev/null
sleep "$settle"
idle_start=$(now)
start_sampler "$out/idle.$ext" "$idle"
sleep "$idle"
stop_sampler
[ -s "$out/idle.$ext" ] || { echo "the $sampler capture is empty, see $out/idle.$ext" >&2; exit 1; }
active_start=$(now)
start_sampler "$out/active.$ext" $((load + 10))
sleep 1
t0=$(now)
bench --seconds "$load" --out "$out/load.jsonl" > "$out/load.txt"
t1=$(now)
stop_sampler
if [ -r "/proc/$SERVER_PID/status" ]; then grep VmHWM "/proc/$SERVER_PID/status" > "$out/rss.txt"; fi
if [ "$(uname -s)" = Darwin ]; then
    # a run longer than the sudo timeout has lost the cached credentials; vmmap may then work without them
    { sudo -n vmmap --summary "$SERVER_PID" || vmmap --summary "$SERVER_PID"; } > "$out/footprint.txt" 2>&1 || true
fi
stop_server
printf '{"sampler": "%s", "interval_ms": %s, "idle_seconds": %s, "idle_start": %s, "active_start": %s, ' \
    "$sampler" "$interval" "$idle" "$idle_start" "$active_start" > "$out/window.json"
printf '"t0": %s, "t1": %s}\n' "$t0" "$t1" >> "$out/window.json"
python3 -I "$repo/scripts/power_summary.py" "$out" --trim "${TRIM_SECONDS:-1}" --bucket "${BUCKET_SECONDS:-10}"
