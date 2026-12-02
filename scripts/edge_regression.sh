#!/usr/bin/env bash
# One-command edge regression. Optionally builds llama-server, runs every configuration in CONFIGS with
# bench_server.sh (and power_window.sh when POWER=1), compares accuracy with the reference (quant_compare.py) and
# latency with ab_compare.py, checks the thresholds and writes summary.json and summary.md (edge_summary.py).
# Exits with status 1 if a check fails.
# usage: scripts/edge_regression.sh NEW_OUT_DIR CONFIGS
# CONFIGS has one configuration per line, "NAME SERVER MODEL [VAR=VALUE...] [SERVER_ARGS...]", with absolute paths
# without spaces; blank lines and lines starting with # are skipped. The VAR=VALUE words are exported for that
# configuration only, for example CTK=q8_0 CTV=q8_0 or LLAMA_RERANK_GRAPH_BUCKETS=0 (see server.sh, also on why NGL=0
# on a GPU build is not a CPU baseline). The remaining words replace the benchmark flags of server.sh (-np 32 -kvu
# -b 8192 -ub 2048). The first configuration is the reference for accuracy and latency, unless REFERENCE names a
# recorded run, for example the F16 run of another platform; then every configuration is compared with that run, for
# accuracy only.
# BUILD="DIR..." first builds llama-server in these llama.cpp trees with build.sh (BACKEND as there; BUILD_DIR only
# with a single tree, since every tree would build into it).
# ROUNDS (3), PARTITION (holdout), SIZES ("1 8 32"), CASES, PORT and POWER (0, or 1 for power_window.sh with its own
# settings) set the run; TIE_LOGIT (0.5), MIN_TOP1 (0.90), MAX_DECISIVE_FLIPS (0) and MIN_DNDCG (-0.03) the checks.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=platform.sh
. "$repo/scripts/platform.sh"
[ $# -eq 2 ] || { echo "usage: edge_regression.sh NEW_OUT_DIR CONFIGS" >&2; exit 1; }
configs=$2
if [ -n "${BUILD_DIR:-}" ] && [ "$(echo ${BUILD:-} | wc -w)" -gt 1 ]; then
    echo "BUILD_DIR would be shared by the trees in BUILD; set it only with a single tree" >&2
    exit 1
fi
cases=${CASES:-$repo/data/cases.jsonl} rounds=${ROUNDS:-3} partition=${PARTITION:-holdout}
read -r -a sizes <<< "${SIZES:-1 8 32}"
if [ -n "${REFERENCE:-}" ]; then
    [ -s "$REFERENCE" ] || { echo "REFERENCE $REFERENCE is missing or empty" >&2; exit 1; }
    reference=$(cd "$(dirname "$REFERENCE")" && pwd)/$(basename "$REFERENCE")
fi
lines=$(grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "$configs" || true)
[ -n "$lines" ] || { echo "no configurations in $configs" >&2; exit 1; }
duplicates=$(echo "$lines" | awk '{ print $1 }' | sort | uniq -d)
[ -z "$duplicates" ] || { echo "configuration names used twice: $duplicates" >&2; exit 1; }
mkdir -p "$(dirname "$1")"
mkdir "$1"
out=$(cd "$1" && pwd)
echo "$lines" > "$out/configs.txt"
{
    date -u +%FT%TZ
    uname -srm
    host_info | grep -vxF "$(uname -srm)" || true
    echo "rounds=$rounds partition=$partition sizes=${sizes[*]} power=${POWER:-0} reference=${reference:-first}"
    echo "tie_logit=${TIE_LOGIT:-0.5} min_top1=${MIN_TOP1:-0.90} max_decisive_flips=${MAX_DECISIVE_FLIPS:-0}" \
        "min_dndcg=${MIN_DNDCG:--0.03}"
    sha256 "$cases"
} > "$out/settings.txt" 2>&1
for dir in ${BUILD:-}; do bash "$repo/scripts/build.sh" "$dir" llama-server; done

names=()
while read -r name server model rest <&3; do
    names+=("$name")
    read -r -a words <<< "$rest"
    envs=() args=() in_args=0
    for word in ${words[@]+"${words[@]}"}; do
        if [ $in_args = 0 ] && [[ $word =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; then
            envs+=("$word")
        else
            in_args=1
            args+=("$word")
        fi
    done
    echo "== $name"
    (
        export MODEL="$model" CASES="$cases"
        for assignment in ${envs[@]+"${envs[@]}"}; do export "$assignment"; done
        if [ $in_args = 1 ]; then export SERVER_ARGS="${args[*]}"; else unset SERVER_ARGS; fi
        {
            echo "== $name: $server $model ${envs[*]-}"
            # shellcheck source=server.sh
            (. "$repo/scripts/server.sh" && echo "server flags: ${common_args[*]} ${bench_args[*]-}")
            server_sha256 "$server"
            sha256 "$model"
            "$server" --version
            "$server" --list-devices
        } >> "$out/settings.txt" 2>&1 || true
        status=0
        bash "$repo/scripts/bench_server.sh" "$server" "$out/$name.jsonl" "$rounds" "$partition" \
            > "$out/$name.bench.txt" 2>&1 < /dev/null || status=$?
        echo "$status" > "$out/$name.status"
        [ "$status" = 0 ] || echo "$name: bench_server.sh exited with status $status, see $out/$name.bench.txt" >&2
        if [ "${POWER:-0}" = 1 ] && [ "$status" = 0 ]; then
            bash "$repo/scripts/power_window.sh" "$server" "$out/$name.power" > "$out/$name.power.txt" 2>&1 \
                < /dev/null || status=$?
            echo "$status" > "$out/$name.power.status"
            [ "$status" = 0 ] || echo "$name: power_window.sh exited with status $status" >&2
        fi
    )
done 3< "$out/configs.txt"

# reference.txt names the first configuration's run relative to OUT_DIR, so edge_summary.py still finds it after the
# directory is moved; a REFERENCE run keeps its absolute path
if [ -n "${REFERENCE:-}" ]; then
    echo "$reference" > "$out/reference.txt"
else
    reference=$out/${names[0]}.jsonl
    echo "${names[0]}.jsonl" > "$out/reference.txt"
fi
for name in "${names[@]}"; do
    run=$out/$name.jsonl
    [ "$run" != "$reference" ] && [ -s "$run" ] || continue
    python3 -I "$repo/scripts/quant_compare.py" "$reference" "$run" --tie-logit "${TIE_LOGIT:-0.5}" \
        --out "$out/acc-$name.json" > "$out/acc-$name.txt" 2>&1 || true
    if [ -z "${REFERENCE:-}" ]; then
        python3 -I "$repo/scripts/ab_compare.py" "$reference" "$run" --out "$out/ab-$name.json" \
            > "$out/ab-$name.txt" 2>&1 || true
    fi
done
python3 -B "$repo/scripts/edge_summary.py" "$out" --cases "$cases" --partition "$partition" --sizes "${sizes[@]}" \
    --rounds "$rounds" --tie-logit "${TIE_LOGIT:-0.5}" --min-top1 "${MIN_TOP1:-0.90}" \
    --max-decisive-flips "${MAX_DECISIVE_FLIPS:-0}" --min-dndcg "${MIN_DNDCG:--0.03}"
