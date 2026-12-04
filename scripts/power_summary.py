"""Summarize one power_window.sh directory: idle and loaded power, energy per request and per document, peak memory.

Power samples come from nvidia-smi (CSV without header or units: timestamp, power.draw.instant, power.draw,
memory.used, temperature.gpu, clocks.sm) or from macOS powermetrics (text with "*** Sampled system activity ...
(200.12ms elapsed) ***" headers and "CPU Power: 812 mW", "GPU Power: ...", "ANE Power: ..." and "Combined Power (CPU +
GPU + ANE): ..." lines, in mW or W). A powermetrics sample uses the combined power when it is printed, otherwise the
sum of the CPU, GPU and ANE lines. NVIDIA power is the board power of GPU 0 (power.draw.instant, or power.draw where
the instant reading is not supported); powermetrics power is the CPU, GPU and ANE of the SoC. They are not the same
quantity, so compare energy across platforms only with that label.

P_idle is the mean over the idle capture; P_active is the mean over [t0 + trim, t1 - trim] of window.json. QPS and
documents per second count load.jsonl over t1 - t0. Energy per request is P_active / QPS (total) and
(P_active - P_idle) / QPS (incremental), and the same per document. The timeline splits the loaded window into
--bucket second slices with their latency and power, to show thermal throttling in a long run; request times inside
the window are estimated from the cumulative request latencies.

Memory: llama.cpp's own buffer sizes and its exit table from memory.log (a separate start with -lv 4); the host peak
resident set (VmHWM, Linux) of the loaded server; the highest device memory.used during the idle and loaded captures
minus the reading before the server started (NVIDIA; device-wide, so other processes count too); and the peak
physical footprint from vmmap (macOS; it includes Metal buffers).

The window is valid when the idle capture and the trimmed loaded window each hold at least --min-samples of the
samples their length and the sampling interval imply. Otherwise, for example when every reading is [N/A] or the
powermetrics text does not parse, power.json lists the problems and the script exits with status 1.

usage: python3 -I power_summary.py DIR [--trim 1] [--bucket 30] [--min-samples 0.8] [--out DIR/power.json]
"""
import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HEADER = re.compile(r"\*\*\* Sampled system activity.*?\(([\d.]+)\s*ms elapsed\)")
POWER = re.compile(r"^\s*(CPU|GPU|ANE|Combined) Power\b[^:\n]*:\s*([\d.]+)\s*(mW|W)\b", re.M)
PRESSURE = re.compile(r"Current pressure level:\s*(\w+)")
BUFFER = re.compile(r"(\S+)\s+(model|KV|compute|output) buffer size =\s*([\d.]+) MiB")
KV_LINE = re.compile(r"llama_kv_cache: size =\s*([\d.]+) MiB \(\s*(\d+) cells.*?K \((\w+)\):\s*([\d.]+) MiB, "
                     r"V \((\w+)\):\s*([\d.]+) MiB")
# the exit table of common_memory_breakdown_print, for example
# "|   - CUDA0 (RTX 5080)   | 16275 = 10459 + (4427 =   603 +    3584 +     239) +        1388 |"
# "|   - Host               |                   323 =   157 +       0 +     166                |"
DEVICE_ROW = re.compile(r"\|\s*- (.+?)\s*\|\s*(\d+) = +(\d+) \+ \(\s*(\d+) = +(\d+) \+ +(\d+) \+ +(\d+)\) "
                        r"\+ +(-?\d+) \|")
HOST_ROW = re.compile(r"\|\s*- (.+?)\s*\|\s*(\d+) = +(\d+) \+ +(\d+) \+ +(\d+)\s*\|")


def number(text):
    try:
        return float(text)
    except ValueError:  # "[N/A]" or "[Not Supported]"
        return None


def nvidia_samples(path, start):
    """One dict per CSV line: epoch seconds, watts, device memory used (MiB), temperature (C) and SM clock (MHz).

    nvidia-smi prints the local time of the capture host, which need not be the time zone of this one. start is the
    epoch when the sampler was launched, which its first sample follows within about a second; time zones differ from
    UTC by whole quarter hours, so rounding the difference to 15 minutes gives the capture host's UTC offset."""
    samples = []
    for line in path.read_text(errors="replace").splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 6:
            continue
        try:
            t = datetime.strptime(fields[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
        watts = number(fields[1])
        if watts is None:
            watts = number(fields[2])
        if watts is not None:
            samples.append(dict(t=t, w=watts, mib=number(fields[3]), temp_c=number(fields[4]),
                                sm_mhz=number(fields[5])))
    if samples:
        offset = round((samples[0]["t"] - start) / 900) * 900
        for s in samples:
            s["t"] -= offset
    return samples


def powermetrics_samples(path, start):
    """One dict per sample: end time (start is the epoch when powermetrics was launched), watts and components."""
    text = path.read_text(errors="replace")
    heads = list(HEADER.finditer(text))
    samples, t = [], start
    for i, head in enumerate(heads):
        body = text[head.end():heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        t += float(head.group(1)) / 1000
        parts = {}
        for name, value, unit in POWER.findall(body):
            # gpu_power repeats "GPU Power"; keep the first line of each name
            parts.setdefault(name.lower(), float(value) / (1000 if unit == "mW" else 1))
        if not parts:
            continue
        watts = parts["combined"] if "combined" in parts else sum(parts.get(k, 0.0) for k in ("cpu", "gpu", "ane"))
        pressure = PRESSURE.search(body)
        samples.append(dict(t=t, w=watts, parts=parts, pressure=pressure.group(1) if pressure else None))
    return samples


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def power_stats(samples):
    result = dict(w=mean(s["w"] for s in samples))
    if samples and "parts" in samples[0]:
        for name in ("cpu", "gpu", "ane", "combined"):
            result[f"{name}_w"] = mean(s["parts"].get(name) for s in samples)
        result["pressure"] = dict(Counter(s["pressure"] for s in samples if s["pressure"]))
    elif samples:
        result.update(temp_c=mean(s["temp_c"] for s in samples), sm_mhz=mean(s["sm_mhz"] for s in samples))
    return result


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * 0.95) - 1]


def latency(rows):
    by_n = defaultdict(list)
    for row in rows:
        by_n[row["n"]].append(row["ms"])
    return {str(n): dict(requests=len(v), p50_ms=statistics.median(v), p95_ms=p95(v)) for n, v in sorted(by_n.items())}


def buffers(log):
    """llama.cpp's buffer sizes in MiB: model and KV summed per buffer, compute and output the largest print."""
    sizes = defaultdict(float)
    for name, kind, mib in BUFFER.findall(log):
        key = f"{kind}/{name}"
        sizes[key] = max(sizes[key], float(mib)) if kind in ("compute", "output") else sizes[key] + float(mib)
    result = dict(sizes)
    kv = KV_LINE.search(log)
    if kv:
        result["kv_summary"] = dict(mib=float(kv.group(1)), cells=int(kv.group(2)), type_k=kv.group(3),
                                    k_mib=float(kv.group(4)), type_v=kv.group(5), v_mib=float(kv.group(6)))
    # on Metal, total - free of a device row is this process's MTLDevice.currentAllocatedSize; on CUDA it is
    # device-wide
    for m in DEVICE_ROW.finditer(log):
        total, free, self_, model, context, compute, unaccounted = map(int, m.groups()[1:])
        result[f"exit/{m.group(1)}"] = dict(total=total, free=free, self=self_, model=model, context=context,
                                            compute=compute, unaccounted=unaccounted)
    for m in HOST_ROW.finditer(log):
        self_, model, context, compute = map(int, m.groups()[1:])
        result[f"exit/{m.group(1)}"] = dict(self=self_, model=model, context=context, compute=compute)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir", type=Path)
    parser.add_argument("--trim", type=float, default=1.0, help="seconds dropped at both ends of the loaded window")
    parser.add_argument("--bucket", type=float, default=30.0, help="seconds per slice of the timeline")
    parser.add_argument("--min-samples", type=float, default=0.8,
                        help="smallest valid fraction of the expected idle and loaded power samples")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    d = args.dir
    window = json.loads((d / "window.json").read_text())
    if window["sampler"] == "powermetrics":
        idle = powermetrics_samples(d / "idle.txt", window["idle_start"])
        active_all = powermetrics_samples(d / "active.txt", window["active_start"])
    else:
        idle = nvidia_samples(d / "idle.csv", window["idle_start"])
        active_all = nvidia_samples(d / "active.csv", window["active_start"])
    t0, t1 = window["t0"], window["t1"]
    active = [s for s in active_all if t0 + args.trim <= s["t"] <= t1 - args.trim]
    rows = [json.loads(line) for line in (d / "load.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    seconds = t1 - t0
    qps, dps = len(rows) / seconds, sum(r["n"] for r in rows) / seconds
    report = dict(sampler=window["sampler"], interval_ms=window["interval_ms"], load_seconds=seconds,
                  requests=len(rows), qps=qps, documents_per_s=dps, latency=latency(rows), idle_samples=len(idle),
                  idle_samples_expected=round(window["idle_seconds"] * 1000 / window["interval_ms"]),
                  active_samples=len(active),
                  active_samples_expected=round((seconds - 2 * args.trim) * 1000 / window["interval_ms"]),
                  idle=power_stats(idle), active=power_stats(active))
    capture = "csv" if window["sampler"] == "nvidia-smi" else "txt"
    report["problems"] = [f"{got} of {expected} expected {name} power samples, see {name}.{capture}"
                          for name, got, expected in
                          (("idle", len(idle), report["idle_samples_expected"]),
                           ("active", len(active), report["active_samples_expected"]))
                          if not got or got < args.min_samples * expected]
    if idle and active:
        p_idle, p_active = report["idle"]["w"], report["active"]["w"]
        report.update(p_idle_w=p_idle, p_active_w=p_active, p_active_sd_w=statistics.pstdev(s["w"] for s in active),
                      mj_per_request=1000 * p_active / qps, mj_per_request_incremental=1000 * (p_active - p_idle) / qps,
                      mj_per_document=1000 * p_active / dps,
                      mj_per_document_incremental=1000 * (p_active - p_idle) / dps)

    # Request i is taken to end at (t1 - t0) * (latency of requests 0..i) / (total latency) into the window. The
    # last slice also takes the remainder, such as the last request that runs past LOAD_SECONDS.
    slices = max(1, int(seconds / args.bucket + 0.5))
    def slice_of(offset):
        return min(slices - 1, max(0, int(offset // args.bucket)))
    latencies, power = [[] for _ in range(slices)], [[] for _ in range(slices)]
    total_ms, done = sum(r["ms"] for r in rows), 0.0
    for row in rows:
        done += row["ms"]
        latencies[slice_of(seconds * done / total_ms)].append(row["ms"])
    for s in active_all:
        if t0 <= s["t"] <= t1:
            power[slice_of(s["t"] - t0)].append(s)
    report["timeline"] = [dict(start_s=k * args.bucket, end_s=seconds if k == slices - 1 else (k + 1) * args.bucket,
                               requests=len(ms),
                               p50_ms=statistics.median(ms) if ms else None, p95_ms=p95(ms) if ms else None,
                               **power_stats(power[k]))
                          for k, ms in enumerate(latencies)]

    memory = dict(llama_buffers_mib=buffers((d / "memory.log").read_text(errors="replace"))
                  if (d / "memory.log").exists() else None)
    if (d / "rss.txt").exists():  # "VmHWM:  812345 kB" from /proc/PID/status
        memory["host_peak_rss_mib"] = int((d / "rss.txt").read_text().split()[1]) / 1024
    used = [s["mib"] for s in idle + active_all if s.get("mib") is not None]
    if used and (d / "base-mib.txt").exists():
        base = float((d / "base-mib.txt").read_text())
        memory.update(device_wide_used_before_mib=base, device_wide_used_peak_mib=max(used),
                      device_wide_delta_peak_mib=max(used) - base)
    if (d / "footprint.txt").exists():  # vmmap --summary on macOS
        peak = re.search(r"Physical footprint \(peak\):\s*([\d.]+)\s*([KMGT]?)", (d / "footprint.txt").read_text())
        if peak:
            scale = {"": 1 / 2 ** 20, "K": 1 / 1024, "M": 1, "G": 1024, "T": 2 ** 20}[peak.group(2)]
            memory["footprint_peak_mib"] = float(peak.group(1)) * scale
    report["memory"] = memory
    out = args.out or d / "power.json"
    with out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("timeline", "memory")}, indent=2))
    print(json.dumps(dict(memory=memory), indent=2))
    if report["problems"]:
        raise SystemExit("invalid power window: " + "; ".join(report["problems"]))


if __name__ == "__main__":
    main()
