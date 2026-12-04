#!/usr/bin/env python3
"""Analyze Nsight Systems SQLite exports for rerank requests into 5 mutually exclusive time buckets.

Buckets per request window [t_req_start, t_req_end]:
  1. host_pre_ms:      start of request until first GPU op
  2. gpu_active_ms:    merged union of all GPU kernels + memcpy + memset across streams
  3. launch_bubble_ms: GPU idle gaps (e_i, s_{i+1}) where next op's host launch API started
                       at or after e_i (GPU starved waiting for host submission)
  4. sync_other_ms:    remaining GPU idle gaps between first and last GPU op (sync, H2D/D2H wait,
                       inter-ubatch host work, or WDDM/hardware scheduling delay after launch)
  5. host_post_ms:     after last GPU op finishes until end of request

With --client, bursts are paired with the client rows in order: --skip leading bursts (server startup and warm-up)
are dropped, each single-document request (n == 1) takes one burst, and the requests with more documents, which must
come last, take one burst each when the remaining bursts match their number, else are reported together. The pairing
is checked: a request's GPU span cannot exceed its wall time, and the steady-state requests of the fixed-shape phase
must launch the same number of kernels. A failed check exits with status 1 and lists the bursts.
"""
import argparse
import json
import sqlite3
import statistics
import sys
from collections import defaultdict


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def classify_kernel(name):
    lo = name.lower()
    if "flash_attn_mask_to_kv_max" in lo:
        return "fa_scan"
    if "flash_attn_stream_k_fixup" in lo:
        return "fa_fixup"
    if "flash_attn" in lo or "fattn" in lo or "fmha" in lo or "flash_fwd" in lo:
        return "fa_main"
    if any(k in lo for k in ("mul_mat", "mmq", "gemm", "cutlass", "cublas", "nvjet", "sm120_xmma", "wgmma", "mmvf")):
        return "gemm_mmq"
    if any(k in lo for k in ("rms_norm", "norm", "rope", "swiglu", "silu", "gelu", "add", "mul", "cpy", "set_rows", "get_rows", "soft_max", "quantize", "unary_gated", "k_bin_bcast")):
        return "elem_norm_rope"
    return "other"


def load_trace(sqlite_path):
    conn = sqlite3.connect(sqlite_path)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    strings = dict(conn.execute("SELECT id, value FROM StringIds"))

    # Runtime APIs by correlationId
    runtime_by_corr = {}
    runtime_list = []
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        for start, end, name_id, corr_id in conn.execute(
            "SELECT start, end, nameId, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
        ):
            name = strings.get(name_id, "")
            runtime_by_corr[corr_id] = (start, end, name)
            runtime_list.append((start, end, name, corr_id))

    # GPU ops: (start, end, kind, name, corr_id, graph_node_id)
    gpu_ops = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        gn_col = "graphNodeId" if "graphNodeId" in cols else "NULL"
        name_col = "demangledName" if "demangledName" in cols else "shortName"
        for start, end, name_id, corr_id, gnode in conn.execute(
            f"SELECT start, end, {name_col}, correlationId, {gn_col} FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ):
            gpu_ops.append((start, end, "kernel", strings.get(name_id, ""), corr_id, gnode))

    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        for start, end, copy_kind, bytes_, corr_id in conn.execute(
            "SELECT start, end, copyKind, bytes, correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY"
        ):
            gpu_ops.append((start, end, "memcpy", f"memcpy_{copy_kind}_{bytes_}", corr_id, None))

    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        for start, end, bytes_, corr_id in conn.execute(
            "SELECT start, end, bytes, correlationId FROM CUPTI_ACTIVITY_KIND_MEMSET"
        ):
            gpu_ops.append((start, end, "memset", f"memset_{bytes_}", corr_id, None))

    syncs = []
    if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" in tables:
        for start, end, sync_type, corr_id in conn.execute(
            "SELECT start, end, syncType, correlationId FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"
        ):
            syncs.append((start, end, sync_type, corr_id))

    gpu_ops.sort(key=lambda x: (x[0], x[1]))
    runtime_list.sort(key=lambda x: x[0])
    syncs.sort(key=lambda x: x[0])
    conn.close()
    return gpu_ops, runtime_by_corr, runtime_list, syncs


def segment_bursts(gpu_ops, gap_ms=8.0):
    """Group GPU ops into bursts separated by idle gaps > gap_ms."""
    if not gpu_ops:
        return []
    gap_ns = int(gap_ms * 1e6)
    bursts = []
    cur = [gpu_ops[0]]
    cur_end = gpu_ops[0][1]
    for op in gpu_ops[1:]:
        if op[0] - cur_end > gap_ns:
            bursts.append(cur)
            cur = [op]
            cur_end = op[1]
        else:
            cur.append(op)
            if op[1] > cur_end:
                cur_end = op[1]
    bursts.append(cur)
    return bursts


def analyze_burst(ops, runtime_by_corr, runtime_list, syncs, wall_ms=None):
    t_first = ops[0][0]
    t_last = max(op[1] for op in ops)
    gpu_span_ns = t_last - t_first

    # Merge intervals while tracking which op starts each merged segment
    # First attach host launch start time to every op
    ops_with_host = []
    for op in ops:
        rt = runtime_by_corr.get(op[4])
        rt_start = rt[0] if rt else None
        rt_end = rt[1] if rt else None
        rt_name = rt[2] if rt else ""
        ops_with_host.append((op[0], op[1], op[2], op[3], op[4], op[5], rt_start, rt_end, rt_name))

    merged = []  # [s, e, first_op_rt_start, first_op_rt_name, first_op_kind]
    for item in ops_with_host:
        s, e, kind, name, corr, gnode, rt_s, rt_e, rt_n = item
        if not merged or s > merged[-1][1]:
            merged.append([s, e, rt_s, rt_n, kind])
        else:
            if e > merged[-1][1]:
                merged[-1][1] = e

    gpu_active_ns = sum(e - s for s, e, *_ in merged)

    # Check gaps between merged active segments
    launch_bubble_ns = 0
    sync_or_sched_gap_ns = 0
    max_gap_ns = 0
    gap_details = []

    # Pre-index sync intervals overlapping this burst
    burst_syncs = [(s, e) for s, e, _, _ in syncs if e >= t_first and s <= t_last]

    def gap_has_sync(gs, ge):
        for ss, se in burst_syncs:
            if ss <= ge and se >= gs:
                return True
        return False

    for i in range(len(merged) - 1):
        gs = merged[i][1]
        ge = merged[i + 1][0]
        gap = ge - gs
        if gap > max_gap_ns:
            max_gap_ns = gap
        next_rt_start = merged[i + 1][2]
        next_rt_name = merged[i + 1][3]
        if gap_has_sync(gs, ge):
            sync_or_sched_gap_ns += gap
            gap_details.append(("sync", gap / 1e6, next_rt_name))
        elif next_rt_start is not None and next_rt_start > gs:
            # GPU went idle at gs, and host didn't even start launching next op until next_rt_start (or submitted late)
            # Attribute min(gap, max(0, next_rt_start - gs)) + submission latency if launch happened during idle
            launch_bubble_ns += gap
            gap_details.append(("launch_starve", gap / 1e6, next_rt_name))
        else:
            # Host already launched before gs, yet GPU waited (WDDM batch flush / hardware queue / stream dep / memcpy)
            sync_or_sched_gap_ns += gap
            gap_details.append(("post_submit_wait", gap / 1e6, next_rt_name))

    # Breakdown by kernel category (raw kernel durations, may slightly exceed merged if concurrent streams)
    cat_ns = defaultdict(int)
    n_kernels = 0
    n_graph_kernels = 0
    n_memcpy = 0
    for s, e, kind, name, corr, gnode, rt_s, rt_e, rt_n in ops_with_host:
        if kind == "kernel":
            n_kernels += 1
            if gnode is not None and gnode != 0:
                n_graph_kernels += 1
            cat_ns[classify_kernel(name)] += (e - s)
        elif kind in ("memcpy", "memset"):
            n_memcpy += 1
            cat_ns["memcpy"] += (e - s)

    # Count distinct runtime API calls in [t_first - 2ms, t_last + 1ms]
    rt_counts = defaultdict(int)
    rt_time_ns = defaultdict(int)
    for s, e, name, corr in runtime_list:
        if e >= t_first - 2_000_000 and s <= t_last + 1_000_000:
            rt_counts[name] += 1
            rt_time_ns[name] += (e - s)

    n_graph_launch = sum(v for k, v in rt_counts.items() if "cudaGraphLaunch" in k)
    n_direct_launch = sum(v for k, v in rt_counts.items() if "cudaLaunchKernel" in k)
    n_graph_inst = sum(v for k, v in rt_counts.items() if "cudaGraphInstantiate" in k)
    n_graph_upd = sum(v for k, v in rt_counts.items() if "cudaGraphExecUpdate" in k)
    n_capture = sum(v for k, v in rt_counts.items() if "cudaStreamBeginCapture" in k)
    n_sync_api = sum(v for k, v in rt_counts.items() if "Synchronize" in k)

    host_pre_post_ms = wall_ms - gpu_span_ns / 1e6 if wall_ms is not None else None
    post_submit_ns = sum(int(d[1] * 1e6) for d in gap_details if d[0] == "post_submit_wait")
    sync_gap_ns = sum(int(d[1] * 1e6) for d in gap_details if d[0] == "sync")

    return dict(
        t_first_ms=t_first / 1e6,
        t_last_ms=t_last / 1e6,
        wall_ms=wall_ms,
        gpu_span_ms=gpu_span_ns / 1e6,
        gpu_active_ms=gpu_active_ns / 1e6,
        launch_bubble_ms=launch_bubble_ns / 1e6,
        sync_gap_ms=sync_gap_ns / 1e6,
        post_submit_wait_ms=post_submit_ns / 1e6,
        host_pre_post_ms=host_pre_post_ms,
        max_gap_ms=max_gap_ns / 1e6,
        n_kernels=n_kernels,
        n_graph_kernels=n_graph_kernels,
        n_direct_launch=n_direct_launch,
        n_graph_launch=n_graph_launch,
        n_capture=n_capture,
        n_graph_inst=n_graph_inst,
        n_graph_upd=n_graph_upd,
        n_sync_api=n_sync_api,
        n_memcpy=n_memcpy,
        cats_ms={k: round(v / 1e6, 3) for k, v in cat_ns.items()},
        rt_launch_cpu_ms=round(sum(v for k, v in rt_time_ns.items() if "Launch" in k) / 1e6, 3),
        rt_sync_cpu_ms=round(sum(v for k, v in rt_time_ns.items() if "Synchronize" in k) / 1e6, 3),
    )


FIXED_PHASE = "n1_fixed"  # the same prompt every time; its first 2 requests warm up and capture graphs


def align(bursts, client_rows, skip=None):
    """Pair bursts with client rows: returns (skip, pairs, tail_rows, tail_bursts), where the tail holds the requests
    with several documents whose bursts could not be paired one to one."""
    n1 = 0
    while n1 < len(client_rows) and client_rows[n1].get("n", 1) == 1:
        n1 += 1
    if any(r.get("n", 1) == 1 for r in client_rows[n1:]):
        raise ValueError("the single-document client rows must come before the rows with several documents")
    if skip is None:
        if len(bursts) < len(client_rows):
            raise ValueError(f"{len(bursts)} bursts for {len(client_rows)} client rows")
        skip = len(bursts) - len(client_rows)  # assumes one burst per request
    if skip < 0 or skip + n1 > len(bursts):
        raise ValueError(f"{len(bursts)} bursts cannot hold {n1} single-document requests after skipping {skip}")
    rest = bursts[skip:]
    pairs = list(zip(client_rows[:n1], rest[:n1]))
    tail_rows, tail_bursts = client_rows[n1:], rest[n1:]
    if len(tail_rows) == len(tail_bursts):
        pairs += list(zip(tail_rows, tail_bursts))
        tail_rows, tail_bursts = [], []
    return skip, pairs, tail_rows, tail_bursts


def check_alignment(pairs):
    """Problems that show bursts paired with the wrong requests."""
    problems = []
    for row, b in pairs:
        if b["gpu_span_ms"] > row["ms"] + 0.5:
            problems.append(f"{row['phase']}#{row['idx']:02d}: GPU span {b['gpu_span_ms']:.2f} ms > wall {row['ms']:.2f} ms")
    fixed = [b["n_kernels"] for row, b in pairs if row["phase"] == FIXED_PHASE][2:]
    if len(set(fixed)) > 1:
        problems.append(f"{FIXED_PHASE} steady-state kernel counts differ: {fixed}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sqlite", help="Path to nsys SQLite file")
    ap.add_argument("--client", help="Optional client JSONL file with phase/idx/ms")
    ap.add_argument("--gap-ms", type=float, default=8.0, help="Idle gap threshold (ms) separating requests")
    ap.add_argument("--min-kernels", type=int, default=50, help="Ignore tiny startup/init bursts below this kernel count")
    ap.add_argument("--skip", type=int, help="Leading bursts (server startup and warm-up) to drop before the first "
                    "request; default: the number of bursts minus the number of client rows, one burst per request")
    ap.add_argument("--json-out", help="Write detailed per-request JSON summary")
    args = ap.parse_args()

    gpu_ops, runtime_by_corr, runtime_list, syncs = load_trace(args.sqlite)
    raw_bursts = segment_bursts(gpu_ops, gap_ms=args.gap_ms)
    bursts = [b for b in raw_bursts if sum(1 for x in b if x[2] == "kernel") >= args.min_kernels]
    analyzed = [analyze_burst(b, runtime_by_corr, runtime_list, syncs) for b in bursts]

    client_rows = [json.loads(l) for l in open(args.client)] if args.client else []
    print(f"Trace: {args.sqlite} | total gpu_ops={len(gpu_ops)} | bursts(>= {args.min_kernels} kernels)={len(bursts)} | client_rows={len(client_rows)}")
    sys.exit(report(analyzed, client_rows, args.skip, args.json_out))


def report(analyzed, client_rows, skip=None, json_out=None):
    """Print the per-request table and the phase medians; returns the exit status."""
    tail_rows, tail_bursts = [], []
    if client_rows:
        try:
            skip, pairs, tail_rows, tail_bursts = align(analyzed, client_rows, skip)
            problems = [f"after skipping {skip} bursts: {p}" for p in check_alignment(pairs)]
        except ValueError as e:
            problems = [str(e)]
        if problems:
            print("The bursts do not match the client rows; pass --skip:", file=sys.stderr)
            for p in problems:
                print(f"  {p}", file=sys.stderr)
            print("bursts (index: kernels, GPU span ms): " +
                  ", ".join(f"{i}: {b['n_kernels']}, {b['gpu_span_ms']:.1f}" for i, b in enumerate(analyzed)), file=sys.stderr)
            return 1
        print(f"Skipping {skip} server startup/warm-up burst(s) before client requests.")
    else:
        pairs = [(None, b) for b in analyzed]

    results = []
    hdr = f"{'label':18s} {'tok':>5s} {'wall':>6s} {'span':>6s} {'gpu':>6s} {'lnchB':>6s} {'syncG':>6s} {'postS':>6s} {'host':>6s} | {'kern':>5s} {'dirL':>5s} {'grpL':>4s} {'cap':>3s} {'maxG':>5s} | {'gemm':>5s} {'fa':>5s} {'elem':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for i, (crow, b) in enumerate(pairs):
        wall_ms = crow["ms"] if crow else None
        res = dict(b, wall_ms=wall_ms, host_pre_post_ms=wall_ms - b["gpu_span_ms"] if crow else None)
        label = f"{crow['phase']}#{crow['idx']:02d}" if crow else f"burst#{i:02d}"
        tok = crow["prompt_tokens"] if crow else 0
        res["label"] = label
        res["phase"] = crow["phase"] if crow else "unknown"
        res["prompt_tokens"] = tok
        results.append(res)
        fa_ms = res["cats_ms"].get("fa_scan", 0) + res["cats_ms"].get("fa_main", 0) + res["cats_ms"].get("fa_fixup", 0)
        gemm_ms = res["cats_ms"].get("gemm_mmq", 0)
        elem_ms = res["cats_ms"].get("elem_norm_rope", 0)
        w_s = f"{wall_ms:6.2f}" if wall_ms is not None else "   n/a"
        h_s = f"{res['host_pre_post_ms']:6.2f}" if res['host_pre_post_ms'] is not None else "   n/a"
        print(f"{label:18s} {tok:5d} {w_s} {res['gpu_span_ms']:6.2f} {res['gpu_active_ms']:6.2f} "
              f"{res['launch_bubble_ms']:6.2f} {res['sync_gap_ms']:6.2f} {res['post_submit_wait_ms']:6.2f} {h_s} | "
              f"{res['n_kernels']:5d} {res['n_direct_launch']:5d} {res['n_graph_launch']:4d} {res['n_capture']:3d} {res['max_gap_ms']:5.2f} | "
              f"{gemm_ms:5.2f} {fa_ms:5.2f} {elem_ms:5.2f}")

    aggregate = None
    if tail_rows:
        wall = sum(r["ms"] for r in tail_rows)
        gpu = sum(b["gpu_active_ms"] for b in tail_bursts)
        aggregate = dict(phases=sorted({r["phase"] for r in tail_rows}), requests=len(tail_rows),
                         bursts=len(tail_bursts), total_wall_ms=wall, total_gpu_active_ms=gpu,
                         n_kernels=sum(b["n_kernels"] for b in tail_bursts))
        print(f"\n{len(tail_rows)} requests with several documents ({', '.join(aggregate['phases'])}) left "
              f"{len(tail_bursts)} bursts, so they are reported together: wall {wall:.1f} ms, GPU active {gpu:.1f} ms "
              f"({100 * gpu / wall:.1f}%), {aggregate['n_kernels']} kernels")

    # Phase medians
    if client_rows:
        print("\n=== Phase Medians (ms) ===")
        by_p = defaultdict(list)
        for r in results:
            by_p[r["phase"]].append(r)
        for p, items in by_p.items():
            # For n1_fixed skip first 2 warmup/capture calls when reporting steady-state
            ss = items[2:] if p == FIXED_PHASE and len(items) > 2 else items
            med = lambda k: statistics.median(x[k] for x in ss if x[k] is not None)
            print(f"  {p:15s} (n={len(ss):2d}): wall={med('wall_ms'):6.2f} span={med('gpu_span_ms'):6.2f} "
                  f"gpu={med('gpu_active_ms'):6.2f} launchB={med('launch_bubble_ms'):6.2f} "
                  f"syncG={med('sync_gap_ms'):6.2f} postSub={med('post_submit_wait_ms'):6.2f} "
                  f"host={med('host_pre_post_ms'):6.2f} | grpL={med('n_graph_launch'):.0f} dirL={med('n_direct_launch'):.0f}")

    if json_out:
        with open(json_out, "w") as f:
            json.dump(results if aggregate is None else results + [dict(aggregate, label="aggregate")], f, indent=2)
    return 0


if __name__ == "__main__":
    main()
