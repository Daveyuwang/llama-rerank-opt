#!/usr/bin/env bash
# Hardware-level FA kernel profiling comparing stock, 0003-only, and 0003+0004 (all) on 3 representative shapes:
#   1) kv=2304, nb=2048, seqs=9, prefix=96  (multi-seq shared prefix: 0003 hole-skip + 0004 whole tiles)
#   2) kv=2048, nb=2048, seqs=1, prefix=0   (short single causal: isolates 0004 whole tiles vs stream-k)
#   3) kv=8192, nb=2048, seqs=1, prefix=0   (long single causal: explains 0003 +0.7% scan/call-site cost)
#
# Usage:
#   scripts/ncu_fa.sh OUT_DIR NAME=TEST_BACKEND_OPS_BIN [NAME=BIN ...]
#
# Modes:
#   MODE=ncu  (default): runs Nsight Compute for SM/Tensor throughput, Achieved Occupancy, DRAM/L2 bytes &
#                        throughput, registers/thread, and top warp stall reasons per kernel.
#                        On WSL2, requires enabling "Allow access to the GPU performance counter to all users"
#                        in Windows NVIDIA Control Panel -> Desktop -> Enable Developer Settings -> Developer
#                        -> Manage GPU Performance Counters, followed by `wsl --shutdown`.
#   MODE=nsys:           runs Nsight Systems per-kernel GPU time and launch count breakdown
#                        (flash_attn_mask_to_KV_max vs flash_attn_ext_f16 vs flash_attn_stream_k_fixup).
set -euo pipefail
out=${1:?usage: ncu_fa.sh OUT_DIR NAME=TEST_BACKEND_OPS_BIN ...}
shift
[ $# -ge 1 ] || { echo "need at least one NAME=BIN" >&2; exit 1; }
mkdir -p "$out"

MODE=${MODE:-ncu}
NCU=${NCU:-/home/yuw/rerank-toolchain/ncu/opt/nvidia/nsight-compute/2026.4.0/ncu}
NSYS=${NSYS:-/home/yuw/rerank-toolchain/nsys/opt/nvidia/nsight-systems/2026.6.1/target-linux-x64/nsys}
CLOCK_CONTROL=${CLOCK_CONTROL:-none}
REPLAY_MODE=${REPLAY_MODE:-kernel}
export LD_LIBRARY_PATH="/home/yuw/rerank-toolchain/env/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"

# 3 representative Qwen3-0.6B shapes (head_dim=128, 16 Q heads, 8 KV heads)
SHAPES=(
    "multiseq_prefix|kv=2304,nb=2048,.*n_seq_diag=9,n_prefix_diag=96$"
    "short_causal|kv=2048,nb=2048,.*n_seq_diag=1,n_prefix_diag=0$"
    "long_causal|kv=8192,nb=2048,.*n_seq_diag=1,n_prefix_diag=0$"
)

METRICS=(
    "gpu__time_duration.sum"
    "sm__throughput.avg.pct_of_peak_sustained_elapsed"
    "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active"
    "sm__warps_active.avg.pct_of_peak_sustained_active"
    "launch__occupancy_limit_registers"
    "launch__registers_per_thread"
    "launch__shared_mem_per_block_allocated"
    "launch__grid_size"
    "dram__bytes.sum"
    "dram__throughput.avg.pct_of_peak_sustained_elapsed"
    "lts__t_bytes.sum"
    "lts__throughput.avg.pct_of_peak_sustained_elapsed"
    "smsp__warps_issue_stalled_long_scoreboard_per_issue_active.pct"
    "smsp__warps_issue_stalled_short_scoreboard_per_issue_active.pct"
    "smsp__warps_issue_stalled_wait_per_issue_active.pct"
    "smsp__warps_issue_stalled_barrier_per_issue_active.pct"
    "smsp__warps_issue_stalled_math_pipe_throttle_per_issue_active.pct"
    "smsp__warps_issue_stalled_not_selected_per_issue_active.pct"
    "smsp__warps_issue_stalled_drain_per_issue_active.pct"
)
METRIC_CSV=$(IFS=,; echo "${METRICS[*]}")

for spec in "$@"; do
    name=${spec%%=*}
    bin=${spec#*=}
    for entry in "${SHAPES[@]}"; do
        sname=${entry%%|*}
        regex=${entry#*|}
        if [ "$MODE" = "ncu" ]; then
            echo "=== NCU: $name / $sname (clock=$CLOCK_CONTROL replay=$REPLAY_MODE) ==="
            # Skip initial warmup launches (3 launches/iter * 3 iters = 9), capture 3 launches (scan + main + optional fixup)
            "$NCU" --metrics "$METRIC_CSV" \
                --clock-control "$CLOCK_CONTROL" \
                --replay-mode "$REPLAY_MODE" \
                --cache-control all \
                -k 'regex:flash_attn' \
                --launch-skip 6 --launch-count 6 \
                --csv --log-file "$out/ncu_${name}_${sname}.csv" \
                "$bin" perf -o FLASH_ATTN_EXT -b CUDA0 -p "$regex" >/dev/null
        else
            echo "=== NSYS FA breakdown: $name / $sname ==="
            "$NSYS" profile --force-overwrite=true -o "$out/nsys_${name}_${sname}" \
                --trace=cuda --sample=none --cpuctxsw=none \
                "$bin" perf -o FLASH_ATTN_EXT -b CUDA0 -p "$regex" > "$out/perf_${name}_${sname}.txt" 2>&1
            "$NSYS" export --force-overwrite=true --type=sqlite \
                -o "$out/nsys_${name}_${sname}.sqlite" "$out/nsys_${name}_${sname}.nsys-rep" >/dev/null 2>&1
            rm -f "$out/nsys_${name}_${sname}.nsys-rep"
        fi
    done
done

if [ "$MODE" = "nsys" ]; then
    python3 - "$out" <<'PY'
import glob, os, sqlite3, statistics, sys
from collections import defaultdict

out = sys.argv[1]
rows = []
for path in sorted(glob.glob(os.path.join(out, "nsys_*.sqlite"))):
    base = os.path.basename(path)[5:-7]
    parts = base.split("_", 1)
    build, shape = parts[0], parts[1]
    c = sqlite3.connect(path)
    by_k = defaultdict(list)
    for s, e, name in c.execute("""
        SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName = s.id
        ORDER BY k.start
    """):
        lo = name.lower()
        if "mask_to_kv_max" in lo:
            tag = "scan"
        elif "stream_k_fixup" in lo:
            tag = "fixup"
        elif "flash_attn_ext" in lo:
            tag = "main"
        else:
            tag = "other"
        by_k[tag].append((e - s) / 1e3)  # us
    c.close()
    # Skip first 5 warmup calls per kernel
    med = {k: (statistics.median(v[5:]) if len(v) > 5 else (statistics.median(v) if v else 0.0)) for k, v in by_k.items()}
    cnt = {k: len(v) for k, v in by_k.items()}
    total = med.get("scan", 0) + med.get("main", 0) + med.get("fixup", 0)
    rows.append((shape, build, med.get("scan", 0), med.get("main", 0), med.get("fixup", 0), total, cnt.get("fixup", 0)))

print(f"{'shape':16s} {'build':8s} | {'scan(us)':>9s} {'main(us)':>9s} {'fixup(us)':>9s} | {'sum(us)':>9s} {'fixup_calls':>11s}")
print("-" * 82)
for shape, build, sc, mn, fx, tot, fxc in sorted(rows):
    print(f"{shape:16s} {build:8s} | {sc:9.2f} {mn:9.2f} {fx:9.2f} | {tot:9.2f} {fxc:11d}")
PY
fi
