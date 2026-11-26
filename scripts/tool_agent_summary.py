"""Summarize complete, matched tool_agent_ab.sh traces without a GPU."""
import argparse
import json
import statistics
from pathlib import Path

from ab_compare import p95
from media_catalog import TASKS


def load(directory, label, rounds=None):
    rows = {}
    task_ids = {task[0] for task in TASKS}
    mode = "rerank" if label in ("stock", "patched") else label
    for session in (1, 2):
        path = directory / f"{label}-s{session}.jsonl"
        batch = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if not batch:
            raise ValueError(f"{path}: empty session")
        for row in batch:
            key = (row["session"], row["repeat"], row["task"])
            if key in rows or row["session"] != session or row["mode"] != mode:
                raise ValueError(f"{path}: duplicate or mismatched record {key}")
            rows[key] = row
        repeats = range(rounds if rounds is not None else max(row["repeat"] for row in batch) + 1)
        if {row["repeat"] for row in batch} != set(repeats):
            raise ValueError(f"{path}: unexpected number of rounds")
        for repeat in repeats:
            if {row["task"] for row in batch if row["repeat"] == repeat} != task_ids:
                raise ValueError(f"{path}: incomplete round {repeat}")
    return rows


def metrics(rows):
    total = [r["total_ms"] for r in rows]
    result = dict(requests=len(rows), correct=sum(r["passed"] for r in rows),
                  in_menu=sum(r["offered_intended"] for r in rows),
                  total_p50_ms=statistics.median(total), total_p95_ms=p95(total),
                  select_p95_ms=p95([r["select_ms"] for r in rows]),
                  planner_p95_ms=p95([r["planner_ms"] for r in rows]),
                  mean_prompt_tokens=statistics.mean(r["prompt_tokens"] for r in rows),
                  failed_tasks=sorted({r["task"] for r in rows if not r["passed"]}))
    if all("cached_tokens" in r for r in rows):
        cached = [r["cached_tokens"] for r in rows]
        result.update(mean_cached_tokens=statistics.mean(cached),
                      reused_fraction=sum(cached) / sum(r["prompt_tokens"] for r in rows),
                      requests_reusing_tokens=sum(n > 0 for n in cached))
    return result


def gpu_memory(directory, prefix):
    samples = [int(line.split(",")[-1]) for line in (directory / f"{prefix}.vram.csv").read_text().splitlines()
               if line.strip()]
    resident = {phase + "_mib": int((directory / f"{prefix}.{phase}-mib").read_text())
                for phase in ("idle", "planner", "ready")}
    return dict(**resident, peak_mib=max(samples), samples=len(samples))


def summarize(directory):
    settings_path = directory / "settings.txt"
    settings = {}
    if settings_path.exists():
        settings = dict(line.split("=", 1) for line in settings_path.read_text().splitlines() if "=" in line)
    labels = settings.get("policies", "direct lexical stock patched").split()
    rounds = int(settings["rounds"]) if "rounds" in settings else None
    runs = {label: load(directory, label, rounds) for label in labels}
    if any(rows.keys() != runs["direct"].keys() for rows in runs.values()):
        raise ValueError("The policies were measured on different sessions, rounds or tasks")
    report = dict(policies={}, comparisons={})
    for label, records in runs.items():
        rows = list(records.values())
        result = metrics(rows)
        result["sessions"] = {}
        for session in (1, 2):
            part = metrics([r for r in rows if r["session"] == session])
            if settings.get("measure_vram") == "1":
                part["gpu"] = gpu_memory(directory, f"{label}-s{session}")
            result["sessions"][str(session)] = part
        report["policies"][label] = result
    for baseline in ("direct", "stock"):
        a, b = runs[baseline], runs["patched"]
        matched = [key for key in a if a[key]["passed"] and b[key]["passed"]]
        report["comparisons"][baseline + "_to_patched"] = dict(
            matched_correct=len(matched),
            matched_p95_ms={name: p95([rows[k]["total_ms"] for k in matched]) if matched else None
                            for name, rows in ((baseline, a), ("patched", b))},
            gained_tasks=sorted({k[2] for k in a if b[k]["passed"] and not a[k]["passed"]}),
            lost_tasks=sorted({k[2] for k in a if a[k]["passed"] and not b[k]["passed"]}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = summarize(args.directory)
    if args.json:
        with args.json.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
    print("policy    success  in menu   select P95   planner P95   total P50   total P95  "
          "mean prompt tokens  mean cached tokens  peak MiB")
    for label, r in report["policies"].items():
        cached = f"{r['mean_cached_tokens']:.1f}" if "mean_cached_tokens" in r else "n/a"
        peaks = [s["gpu"]["peak_mib"] for s in r["sessions"].values() if "gpu" in s]
        peak = str(max(peaks)) if peaks else "n/a"
        print(f"{label:8} {r['correct']:2}/{r['requests']:<4}  {r['in_menu']:2}/{r['requests']:<4} "
              f"{r['select_p95_ms']:10.1f} {r['planner_p95_ms']:13.1f}"
              f"{r['total_p50_ms']:12.1f} {r['total_p95_ms']:11.1f}{r['mean_prompt_tokens']:20.1f}"
              f"{cached:>20} {peak:>9}")
    for session in ("1", "2"):
        stock = report["policies"]["stock"]["sessions"][session]["total_p95_ms"]
        patched = report["policies"]["patched"]["sessions"][session]["total_p95_ms"]
        print(f"Session {session} full-path P95: stock {stock:.1f} ms, patched {patched:.1f} ms")


if __name__ == "__main__":
    main()
