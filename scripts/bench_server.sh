#!/usr/bin/env bash
# Start one server, run a discarded warm-up round and then ROUNDS measured rounds of rerank_bench.py on PARTITION, one
# request at a time. For llama-server it also prints how many prompt tokens the server processed in the measured rounds.
# usage: MODEL=model.gguf scripts/bench_server.sh SERVER OUT.jsonl ROUNDS PARTITION
# SERVER is a llama-server binary (run with the configuration in SERVER_ARGS, see server.sh), or vllm:DIR to serve the
# Hugging Face checkpoint in DIR with vLLM (VLLM_ARGS adds vLLM options). CASES defaults to data/cases.jsonl, PORT to
# 8090, SIZES (candidates per request) to "1 8 32". The server log goes next to OUT.jsonl. NGL, FA, CTX, CTK and CTV
# replace the common llama-server flags, see server.sh. WARMUP_PARTITION is the partition of the warm-up round (default
# PARTITION), and BENCH_ARGS adds rerank_bench.py run options to both, e.g. --each-candidate.
# macOS: scripts/build.sh builds Metal (BACKEND=metal); server.sh says why NGL=0 on it is not a clean CPU arm.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=server.sh
. "$repo/scripts/server.sh"
[ $# -eq 4 ] || { echo "usage: bench_server.sh SERVER OUT.jsonl ROUNDS PARTITION" >&2; exit 1; }
server=$1 out=$2 rounds=$3 partition=$4
cases=${CASES:-$repo/data/cases.jsonl}
read -r -a sizes <<< "${SIZES:-1 8 32}"
warmup=${out%.jsonl}.warmup.jsonl

trap stop_server EXIT
# ${a[@]+"${a[@]}"} expands an array that may be empty: bash before 4.4 reports an empty array as unbound under set -u.
client_args=()
if [[ $server == vllm:* ]]; then
    read -r -a vllm_args <<< "${VLLM_ARGS:-}"
    start_vllm "${server#vllm:}" "${out%.jsonl}.server.log" ${vllm_args[@]+"${vllm_args[@]}"}
    client_args=(--qwen3-template)
else
    start_server "$server" "${out%.jsonl}.server.log" --metrics ${bench_args[@]+"${bench_args[@]}"}
fi
metric() {
    [[ $server == vllm:* ]] && return 0
    curl -fs "http://127.0.0.1:$PORT/metrics" | awk -v k="$1" '$1 == k { print $2 }'
}
read -r -a bench_extra <<< "${BENCH_ARGS:-}"
bench() {  # PARTITION RUN_OPTIONS...
    local part=$1
    shift
    python3 -I "$repo/scripts/rerank_bench.py" run --cases "$cases" --partition "$part" --port "$PORT" \
        --sizes "${sizes[@]}" ${client_args[@]+"${client_args[@]}"} ${bench_extra[@]+"${bench_extra[@]}"} "$@"
}

rm -f "$warmup"
bench "${WARMUP_PARTITION:-$partition}" --rounds 1 --out "$warmup" > /dev/null
rm -f "$warmup"
before=$(metric llamacpp:prompt_tokens_total)
bench "$partition" --rounds "$rounds" --out "$out"
after=$(metric llamacpp:prompt_tokens_total)
if [ -n "$before" ]; then
    python3 -c "b, a = float('$before'), float('$after'); print('prompt tokens processed in the measured rounds:', round(a - b), '(the server prints the counter with 6 significant digits)' if a >= 1e6 else '')"
fi
