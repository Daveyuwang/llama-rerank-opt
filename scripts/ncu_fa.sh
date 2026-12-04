#!/usr/bin/env bash
# Hardware-level FA kernel profiling comparing stock, 0003-only, and 0003+0004 (all) on 3 representative shapes:
#   1) kv=2304, nb=2048, seqs=9, prefix=96  (multi-seq shared prefix: 0003 hole-skip + 0004 whole tiles)
#   2) kv=2048, nb=2048, seqs=1, prefix=0   (short single causal: isolates 0004 whole tiles vs stream-k)
#   3) kv=8192, nb=2048, seqs=1, prefix=0   (long single causal: explains 0003 +0.7% scan/call-site cost)
#
# Usage:
#   scripts/ncu_fa.sh OUT_DIR NAME=TEST_BACKEND_OPS_BIN [NAME=BIN ...]
#   scripts/ncu_fa.sh OUT_DIR   # summarize existing ncu_*.csv captures on CPU
#
# Modes:
#   MODE=ncu  (default): runs Nsight Compute for SM/Tensor throughput, Achieved Occupancy, DRAM/L2 bytes &
#                        throughput, registers/thread, and top warp stall reasons per kernel.
#                        On WSL2, requires enabling "Allow access to the GPU performance counter to all users"
#                        in Windows NVIDIA Control Panel -> Desktop -> Enable Developer Settings -> Developer
#                        -> Manage GPU Performance Counters, followed by `wsl --shutdown`.
#   MODE=nsys:           runs Nsight Systems per-kernel GPU time and launch count breakdown
#                        (flash_attn_mask_to_KV_max vs flash_attn_ext_f16 vs flash_attn_stream_k_fixup).
#                        test-backend-ops perf replays CUDA Graphs, so the trace records graph nodes
#                        (--cuda-graph-trace=node); without it only the launches before capture appear.
set -euo pipefail
out=${1:?usage: ncu_fa.sh OUT_DIR [NAME=TEST_BACKEND_OPS_BIN ...]}
shift
MODE=${MODE:-ncu}
if [ "$#" -eq 0 ] && { [ "$MODE" != ncu ] || ! compgen -G "$out/ncu_*.csv" >/dev/null; }; then
    echo "supply NAME=BIN or a directory of existing ncu_*.csv captures" >&2
    exit 1
fi
mkdir -p "$out"

NCU=${NCU:-/home/yuw/rerank-toolchain/ncu/opt/nvidia/nsight-compute/2026.4.0/ncu}
NSYS=${NSYS:-/home/yuw/rerank-toolchain/nsys/opt/nvidia/nsight-systems/2026.6.1/target-linux-x64/nsys}
CLOCK_CONTROL=${CLOCK_CONTROL:-none}
REPLAY_MODE=${REPLAY_MODE:-kernel}
LAUNCH_SKIP=${LAUNCH_SKIP:-3}
LAUNCH_COUNT=${LAUNCH_COUNT:-9}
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
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
    "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active"
    "sm__inst_executed.sum"
    "sm__cycles_active.avg"
    "sm__cycles_active.max"
    "sm__warps_active.avg.pct_of_peak_sustained_active"
    "launch__occupancy_limit_registers"
    "launch__registers_per_thread"
    "launch__shared_mem_per_block_allocated"
    "launch__grid_size"
    "dram__bytes.sum"
    "dram__throughput.avg.pct_of_peak_sustained_elapsed"
    "lts__t_bytes.sum"
    "lts__throughput.avg.pct_of_peak_sustained_elapsed"
    "lts__t_sector_hit_rate.pct"
    "lts__t_sectors_srcunit_tex_lookup_miss.sum"
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio"
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"
    "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio"
    "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio"
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio"
    "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio"
    "smsp__average_warps_issue_stalled_drain_per_issue_active.ratio"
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
            # Skip initial warmup launches, then capture multiple full iterations (scan + main + optional fixup).
            "$NCU" --metrics "$METRIC_CSV" \
                --clock-control "$CLOCK_CONTROL" \
                --replay-mode "$REPLAY_MODE" \
                --cache-control all \
                -k 'regex:flash_attn' \
                --launch-skip "$LAUNCH_SKIP" --launch-count "$LAUNCH_COUNT" \
                --csv --log-file "$out/ncu_${name}_${sname}.csv" \
                "$bin" perf -o FLASH_ATTN_EXT -b CUDA0 -p "$regex" >/dev/null
        else
            echo "=== NSYS FA breakdown: $name / $sname ==="
            "$NSYS" profile --force-overwrite=true -o "$out/nsys_${name}_${sname}" \
                --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
                "$bin" perf -o FLASH_ATTN_EXT -b CUDA0 -p "$regex" > "$out/perf_${name}_${sname}.txt" 2>&1
            "$NSYS" export --force-overwrite=true --type=sqlite \
                -o "$out/nsys_${name}_${sname}.sqlite" "$out/nsys_${name}_${sname}.nsys-rep" >/dev/null 2>&1
            rm -f "$out/nsys_${name}_${sname}.nsys-rep"
        fi
    done
done

if [ "$MODE" = "ncu" ]; then
    python3 - "$out" <<'PY'
import csv, glob, json, os, statistics, sys
from collections import defaultdict

out = sys.argv[1]

TIME_TO_US = {"ns": 1e-3, "us": 1.0, "usecond": 1.0, "ms": 1e3, "msecond": 1e3, "s": 1e6, "second": 1e6}
BYTES_TO_MB = {"byte": 1e-6, "Kbyte": 1e-3, "Mbyte": 1.0, "Gbyte": 1e3}

def classify(name):
    lo = name.lower()
    if "mask_to_kv_max" in lo:
        return "scan"
    if "stream_k_fixup" in lo:
        return "fixup"
    if "flash_attn_ext" in lo:
        return "main"
    return "other"

def parse_csv(path):
    with open(path, newline="") as f:
        lines = [ln for ln in f if ln.startswith('"')]
    by_id = defaultdict(dict)
    kname = {}
    for row in csv.DictReader(lines):
        kid = row["ID"]
        kname[kid] = classify(row["Kernel Name"])
        m = row["Metric Name"]
        u = row["Metric Unit"].strip()
        raw = row["Metric Value"].replace(",", "").strip()
        try:
            val = float(raw)
        except ValueError:
            continue
        if m == "gpu__time_duration.sum" and u in TIME_TO_US:
            val *= TIME_TO_US[u]
        elif m in ("dram__bytes.sum", "lts__t_bytes.sum") and u in BYTES_TO_MB:
            val *= BYTES_TO_MB[u]
        by_id[kid][m] = val
    by_tag = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    for kid, metrics in by_id.items():
        tag = kname[kid]
        counts[tag] += 1
        for m, v in metrics.items():
            by_tag[tag][m].append(v)
    return {
        tag: {"_n": counts[tag], **{m: statistics.median(vals) for m, vals in mdict.items()}}
        for tag, mdict in by_tag.items()
    }

data = {}
for path in sorted(glob.glob(os.path.join(out, "ncu_*.csv"))):
    base = os.path.basename(path)[4:-4]
    build, shape = base.split("_", 1)
    data[(shape, build)] = parse_csv(path)

shape_order = ["multiseq_prefix", "short_causal", "long_causal"]
build_order = ["stock", "0003", "all"]
keys = sorted(
    data.keys(),
    key=lambda k: (
        shape_order.index(k[0]) if k[0] in shape_order else 99,
        build_order.index(k[1]) if k[1] in build_order else 99,
        k,
    ),
)

print("=== NCU Hardware Counters (median across captured launches, units: us, MB=1e6B, %=pct of peak) ===")
print(f"{'shape':15s} {'build':6s} {'kern':5s} {'n':>2s} | {'grid':>5s} {'reg':>3s} {'us':>8s} | {'DRAM_MB':>7s} {'DRAM%':>5s} {'L2_MB':>7s} {'L2msMB':>6s} {'L2%':>5s} {'L2hit':>5s} | {'SM%':>5s} {'TCcyc':>5s} {'TCins':>5s} {'Occ%':>5s} {'SMbal':>5s} {'InstM':>6s}")
print("-" * 135)
main_kernels = {}
for shape, build in keys:
    by_tag = data[(shape, build)]
    for tag in ("scan", "main", "fixup"):
        if tag not in by_tag:
            continue
        m = by_tag[tag]
        c_avg = m.get("sm__cycles_active.avg", 0.0)
        c_max = m.get("sm__cycles_active.max", 0.0)
        bal = 100.0 * c_avg / c_max if c_max > 0 else 0.0
        if tag == "main":
            main_kernels.setdefault(shape, {})[build] = {
                "median_us": m.get("gpu__time_duration.sum"),
                "sm_balance_pct": bal if c_max > 0 and "sm__cycles_active.avg" in m else None,
            }
        l2_miss_mb = m.get("lts__t_sectors_srcunit_tex_lookup_miss.sum", 0.0) * 32.0 / 1e6
        print(
            f"{shape:15s} {build:6s} {tag:5s} {int(m.get('_n', 0)):2d} | "
            f"{m.get('launch__grid_size', 0):5.0f} "
            f"{m.get('launch__registers_per_thread', 0):3.0f} "
            f"{m.get('gpu__time_duration.sum', 0):8.2f} | "
            f"{m.get('dram__bytes.sum', 0):7.2f} "
            f"{m.get('dram__throughput.avg.pct_of_peak_sustained_elapsed', 0):5.1f} "
            f"{m.get('lts__t_bytes.sum', 0):7.2f} "
            f"{l2_miss_mb:6.2f} "
            f"{m.get('lts__throughput.avg.pct_of_peak_sustained_elapsed', 0):5.1f} "
            f"{m.get('lts__t_sector_hit_rate.pct', 0):5.1f} | "
            f"{m.get('sm__throughput.avg.pct_of_peak_sustained_elapsed', 0):5.1f} "
            f"{m.get('sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active', 0):5.1f} "
            f"{m.get('sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active', 0):5.1f} "
            f"{m.get('sm__warps_active.avg.pct_of_peak_sustained_active', 0):5.1f} "
            f"{bal:5.1f} "
            f"{m.get('sm__inst_executed.sum', 0)/1e6:6.2f}"
        )

with open(os.path.join(out, "fa_ncu_main.json"), "w", encoding="utf-8") as handle:
    json.dump(main_kernels, handle, indent=2)
    handle.write("\n")

print()
print("=== NCU Warp Stalls (avg warps stalled per active issue cycle; ratio = cycles/inst) ===")
stalls = [
    ("long_sb", "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"),
    ("short_sb", "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"),
    ("wait", "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio"),
    ("barrier", "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"),
    ("math", "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio"),
    ("mio", "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio"),
    ("lg", "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio"),
    ("not_sel", "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio"),
    ("drain", "smsp__average_warps_issue_stalled_drain_per_issue_active.ratio"),
]
hdr = " ".join(f"{k:>8s}" for k, _ in stalls)
print(f"{'shape':15s} {'build':6s} {'kern':5s} | {hdr}")
print("-" * (31 + len(hdr)))
for shape, build in keys:
    by_tag = data[(shape, build)]
    for tag in ("scan", "main", "fixup"):
        if tag not in by_tag:
            continue
        m = by_tag[tag]
        vals = " ".join(f"{m.get(col, 0):8.2f}" for _, col in stalls)
        print(f"{shape:15s} {build:6s} {tag:5s} | {vals}")
PY
elif [ "$MODE" = "nsys" ]; then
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
