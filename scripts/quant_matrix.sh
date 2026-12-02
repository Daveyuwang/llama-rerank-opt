#!/usr/bin/env bash
# Weight and KV cache quantization matrix (plan E1.1 and E1.2), in two modes.
# quantize: from one F16 reranker GGUF, writes into OUT_DIR the calibration text of the dev partition
#   (make_calibration.py), its importance matrix (llama-imatrix run as a causal LM, so without --embedding or
#   --pooling; the rank head cls.output gets no entry), and the Q8_0, Q4_K_M and IQ4_XS models. The two 4-bit models
#   use the importance matrix and keep the two-row rank head at q8_0 (--tensor-type 'cls\.output=q8_0'); CONTROL=1
#   adds an accuracy-only Q4_K_M without importance matrix, with the same q8_0 rank head, so that it differs from the
#   other Q4_K_M only by the importance matrix. The manifest
#   BASE.manifest.txt holds the exact commands, the tool versions, the host and the sha256 of every input and output,
#   and the quantize logs show the type chosen for every tensor.
# run: runs each configuration (model size, weights, KV cache type) through ab_holdout.sh with the servers STOCK and
#   PATCHED, one directory per configuration under NEW_OUT_DIR, the KV cache type set through CTK and CTV of
#   server.sh. Then it compares the accuracy of every configuration with the first configuration of the same model
#   size (F16 weights for 0.6B, Q8_0 for 4B), and of every quantized KV cache with the same weights and F16 KV (c5
#   and c6 with c2, c7 with c3, d3 with d2), for each server (quant_compare.py, acc-SERVER-REF-CONFIG.json). A
#   comparison whose reference configuration did not run in this pass is skipped with a message.
# usage: BIN_DIR=DIR scripts/quant_matrix.sh quantize DIR/NAME-f16.gguf OUT_DIR
#        STOCK=BIN PATCHED=BIN MODELS=DIR scripts/quant_matrix.sh run NEW_OUT_DIR
# quantize: BIN_DIR holds llama-imatrix and llama-quantize; BIN_LD_LIBRARY_PATH, when set, becomes their
#   LD_LIBRARY_PATH (and nothing else's). NGL (99) sets the layers llama-imatrix offloads; CASES the workload. The
#   models are named NAME-q8_0.gguf, NAME-q4_k_m.gguf, NAME-iq4_xs.gguf and NAME-q4_k_m-noimatrix-q8head.gguf.
# run: MODELS holds qwen3-reranker-{0.6b,4b}-{f16,q8_0,q4_k_m,iq4_xs}.gguf (MODEL_PREFIX replaces "qwen3-reranker-").
#   CONFIGS="c1 c5 ..." runs only these; REVERSE=1 runs them in reverse order (the second pass); SESSIONS, ROUNDS,
#   SERVER_ARGS, NGL, CASES and PORT as in ab_holdout.sh and server.sh. Pool the passes of a configuration with
#   pool_runs.py. Configurations: c1 to c7 are 0.6B with F16, Q8_0, Q4_K_M or IQ4_XS weights and F16 KV, Q8_0 weights
#   with q8_0 or q4_0 KV, and Q4_K_M weights with q8_0 KV; d1 to d3 are 4B with Q8_0 or Q4_K_M weights and F16 KV,
#   and Q4_K_M weights with q8_0 KV.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=platform.sh
. "$repo/scripts/platform.sh"
cases=${CASES:-$repo/data/cases.jsonl}
matrix="c1 0.6b f16 f16
c2 0.6b q8_0 f16
c3 0.6b q4_k_m f16
c4 0.6b iq4_xs f16
c5 0.6b q8_0 q8_0
c6 0.6b q8_0 q4_0
c7 0.6b q4_k_m q8_0
d1 4b q8_0 f16
d2 4b q4_k_m f16
d3 4b q4_k_m q8_0"
# accuracy comparisons, "REFERENCE CONFIG": each configuration against the first of its model size, and each
# quantized KV cache against the same weights with F16 KV (the KV cache alone)
pairs="c1 c2
c1 c3
c1 c4
c1 c5
c1 c6
c1 c7
c2 c5
c2 c6
c3 c7
d1 d2
d1 d3
d2 d3"

# tool NAME LABEL ARGS...: records the command in the manifest and runs BIN_DIR/NAME with its output in
# OUT_DIR/BASE-LABEL.log
tool() {
    local name=$1 log=$dir/$base-$2.log
    shift 2
    local cmd=("$BIN_DIR/$name" "$@")
    if [ -n "${BIN_LD_LIBRARY_PATH:-}" ]; then cmd=(env "LD_LIBRARY_PATH=$BIN_LD_LIBRARY_PATH" "${cmd[@]}"); fi
    { printf '$'; printf ' %q' "${cmd[@]}"; printf ' > %q 2>&1\n' "$log"; } >> "$manifest"
    "${cmd[@]}" > "$log" 2>&1 || { tail -n 20 "$log" >&2; echo "$name failed, see $log" >&2; exit 1; }
}

quantize() {
    f16=$1 dir=$2
    : "${BIN_DIR:?set BIN_DIR to the directory with llama-imatrix and llama-quantize}"
    case $f16 in *-f16.gguf) ;; *) echo "the F16 model name must end in -f16.gguf" >&2; exit 1 ;; esac
    base=$(basename "$f16" -f16.gguf)
    mkdir -p "$dir"
    manifest=$dir/$base.manifest.txt
    calib=$dir/calib-dev.txt imatrix=$dir/$base-imatrix-dev.gguf
    labels=(q8_0 q4_k_m iq4_xs)
    if [ "${CONTROL:-0}" = 1 ]; then labels+=(q4_k_m-noimatrix-q8head); fi
    outputs=() logs=()
    for label in "${labels[@]}"; do outputs+=("$dir/$base-$label.gguf"); logs+=("$dir/$base-$label.log"); done
    for file in "$manifest" "$imatrix" "${outputs[@]}"; do
        [ ! -e "$file" ] || { echo "$file exists; use a new OUT_DIR or remove it" >&2; exit 1; }
    done
    # The calibration text depends only on the workload, so a second model in the same OUT_DIR reuses it, but only
    # if the sidecar file says it was made from the same CASES.
    cases_digest=$(sha256 "$cases" | cut -d' ' -f1)
    if [ -e "$calib" ] && [ "$(cat "$calib.cases-sha256" 2> /dev/null)" != "$cases_digest" ]; then
        echo "$calib was not made from $cases (see $calib.cases-sha256); use a new OUT_DIR" >&2
        exit 1
    fi
    {
        echo "# quant_matrix.sh quantize $f16 $dir, $(date -u +%FT%TZ)"
        uname -srm
        host_info | grep -vxF "$(uname -srm)" || true
    } > "$manifest" 2>&1

    if [ -e "$calib" ]; then
        echo "# reusing $calib, made from the same CASES" >> "$manifest"
    else
        echo "\$ python3 -B $repo/scripts/make_calibration.py $cases $calib" >> "$manifest"
        python3 -B "$repo/scripts/make_calibration.py" "$cases" "$calib" | tee -a "$manifest"
        echo "$cases_digest" > "$calib.cases-sha256"
    fi
    tool llama-imatrix version --version
    # -c 512 -b 512 evaluates one 512-token chunk per pass; --parse-special reads the template's special tokens as
    # tokens, as llama-server does for rerank prompts
    tool llama-imatrix imatrix -m "$f16" -f "$calib" --parse-special -c 512 -b 512 -ngl "${NGL:-99}" -fa on --no-ppl \
        -o "$imatrix"
    tool llama-quantize q8_0 "$f16" "${outputs[0]}" Q8_0
    tool llama-quantize q4_k_m --imatrix "$imatrix" --tensor-type 'cls\.output=q8_0' "$f16" "${outputs[1]}" Q4_K_M
    tool llama-quantize iq4_xs --imatrix "$imatrix" --tensor-type 'cls\.output=q8_0' "$f16" "${outputs[2]}" IQ4_XS
    if [ "${CONTROL:-0}" = 1 ]; then
        tool llama-quantize q4_k_m-noimatrix-q8head --tensor-type 'cls\.output=q8_0' "$f16" "${outputs[3]}" Q4_K_M
    fi
    {
        echo "# llama-imatrix --version"
        cat "$dir/$base-version.log"
        echo "# llama-quantize build"
        grep -m 1 '^version:' "${logs[0]}" || true
        echo "# imatrix chunks"
        grep 'computing over' "$dir/$base-imatrix.log" || true
        echo "# rank head and token embedding types (the override and the type converted to)"
        grep -H -E '(cls\.output|token_embd)\.weight' "${logs[@]}" || true
        echo "# sha256"
        sha256 "$f16" "$cases" "$calib" "$imatrix" "${outputs[@]}"
    } >> "$manifest"
    echo "wrote ${outputs[*]} and $manifest"
}

run_matrix() {
    out=$1
    : "${STOCK:?set STOCK to the stock llama-server}" "${PATCHED:?set PATCHED to the patched llama-server}"
    : "${MODELS:?set MODELS to the directory with the quantized models}"
    for name in ${CONFIGS:-}; do
        awk -v name="$name" '$1 == name { found = 1 } END { exit !found }' <<< "$matrix" ||
            { echo "CONFIGS: $name is not a configuration of the matrix" >&2; exit 1; }
    done
    # one line per selected configuration, "NAME SIZE KV MODEL", in the order of the run; the model path comes last
    # so that it may contain spaces
    order= names=" "
    while read -r name size weights kv; do
        if [ -z "${CONFIGS:-}" ] || [[ " $CONFIGS " == *" $name "* ]]; then
            model=$MODELS/${MODEL_PREFIX:-qwen3-reranker-}$size-$weights.gguf
            [ -f "$model" ] || { echo "$name: $model is missing" >&2; exit 1; }
            names="$names$name "
            if [ "${REVERSE:-0}" = 1 ]; then
                order="$name $size $kv $model"$'\n'"$order"
            else
                order="$order$name $size $kv $model"$'\n'
            fi
        fi
    done <<< "$matrix"
    [ -n "$order" ] || { echo "CONFIGS selects none of the configurations" >&2; exit 1; }

    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    {
        echo "# quant_matrix.sh run $out, $(date -u +%FT%TZ)"
        echo "reverse=${REVERSE:-0} sessions=${SESSIONS:-2} rounds=${ROUNDS:-5} configs=${CONFIGS:-all}"
        uname -srm
        host_info | grep -vxF "$(uname -srm)" || true
        server_sha256 "$STOCK" "$PATCHED"
        sha256 "$cases"
        "$STOCK" --version
        "$PATCHED" --version
    } > "$out/settings.txt" 2>&1 || true
    while read -r name size kv model <&3; do
        [ -n "$name" ] || continue
        {
            echo "$name: model=$model kv=$kv"
            sha256 "$model"
            # shellcheck source=server.sh
            (export CTK=$kv CTV=$kv && . "$repo/scripts/server.sh" &&
                echo "server flags: ${common_args[*]} ${bench_args[*]-}")
        } >> "$out/settings.txt" 2>&1
        echo "== $name: $(basename "$model"), $kv KV cache"
        MODEL=$model CTK=$kv CTV=$kv CASES=$cases bash "$repo/scripts/ab_holdout.sh" "$out/$name" \
            stock="$STOCK" patched="$PATCHED"
    done 3<<< "$order"

    # accuracy comparisons within each server
    while read -r ref name <&3; do
        [[ $names == *" $name "* ]] || continue
        if [[ $names != *" $ref "* ]]; then
            echo "== skipped $ref -> $name: $ref did not run in this pass"
            continue
        fi
        for server in stock patched; do
            acc=$out/acc-$server-$ref-$name
            python3 -I "$repo/scripts/quant_compare.py" "$out/$ref/$server.jsonl" "$out/$name/$server.jsonl" \
                --out "$acc.json" > "$acc.txt"
            echo "== $server: $ref -> $name"
            cat "$acc.txt"
        done
    done 3<<< "$pairs"
}

usage="usage: quant_matrix.sh quantize F16.gguf OUT_DIR | run NEW_OUT_DIR"
case "${1:-} $#" in
    "quantize 3") quantize "$2" "$3" ;;
    "run 2") run_matrix "$2" ;;
    *) echo "$usage" >&2; exit 1 ;;
esac
