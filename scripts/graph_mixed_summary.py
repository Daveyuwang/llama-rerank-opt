"""Summarize graph_mixed_ab.sh request logs, checking all builds saw the same open-loop schedule."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from openloop import p95, poisson_arrivals


def metrics(rows, elapsed):
    by_size = {}
    for n in (8, 32):
        group = [r for r in rows if r["n"] == n]
        ok = [r for r in group if r["error"] is None]
        latencies = [(r["finished_s"] - r["scheduled_s"]) * 1000 for r in ok]
        dispatch = [(r["dispatched_s"] - r["scheduled_s"]) * 1000 for r in group]
        by_size[str(n)] = dict(sent=len(group), completed=len(ok), failures=len(group) - len(ok),
                               completed_rps=len(ok) / elapsed,
                               p50_ms=statistics.median(latencies) if ok else None,
                               p95_ms=p95(latencies) if ok else None, dispatch_p95_ms=p95(dispatch))
    return by_size


def summarize(directory):
    header = (directory / "settings.txt").read_text().splitlines()[0]
    settings_text, order_text = header.split(" orders=")
    settings = dict(field.split("=", 1) for field in settings_text.split())
    orders = order_text.split()
    seconds = int(settings["seconds"])
    report = {}
    for rate8 in map(int, settings["small_rates"].split(",")):
        sessions = []
        pooled = {arm: [] for arm in orders[0]}
        elapsed = Counter()
        for session, order in enumerate(orders, 1):
            by_arm = {}
            reference = None
            seed = (session - 1) * 10000
            expected = sorted((t, n) for n, rate in ((8, rate8), (32, int(settings["large_rate"])))
                              for t in poisson_arrivals(rate, seconds, seed))
            for arm in order:
                path = directory / f"{arm}-s{session}-r{rate8}.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                schedule = [(r["scheduled_s"], r["n"], r["id"]) for r in rows]
                if [(t, n) for t, n, _ in schedule] != expected:
                    raise ValueError(f"Missing or changed arrivals in {path}")
                if reference is not None and schedule != reference:
                    raise ValueError(f"Query schedule differs in {path}")
                reference = schedule
                window = max(seconds, max(r["finished_s"] for r in rows))
                by_arm[arm] = dict(elapsed_s=window, sizes=metrics(rows, window))
                pooled[arm].extend(rows)
                elapsed[arm] += window
            sessions.append(by_arm)
        report[str(rate8)] = dict(sessions=sessions,
                                  pooled={arm: metrics(rows, elapsed[arm]) for arm, rows in pooled.items()})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(args.directory)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
