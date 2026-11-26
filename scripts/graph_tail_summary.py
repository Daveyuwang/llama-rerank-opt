"""Summarize a graph_tail_ab.sh run from its per-session requests and settings."""
import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path

from ab_compare import p95


def latency(rows, n):
    ms = [r["ms"] for r in rows]
    return dict(requests=len(ms), p50_ms=statistics.median(ms), p95_ms=p95(ms),
                above_100_ms=sum(t > 100 for t in ms), candidates_per_second=1000*n*len(ms)/sum(ms))


def summarize(directory):
    settings = (directory / "settings.txt").read_text().splitlines()[0]
    match = re.fullmatch(r"partition=(\w+) sizes=([\d ]+) measured_rounds=(\d+) orders=([A-C ]+)", settings)
    if not match:
        raise ValueError(f"Unrecognized settings: {settings}")
    partition, sizes, rounds, orders = match.groups()
    sizes = [int(n) for n in sizes.split()]
    rounds = int(rounds)
    orders = orders.split()
    arms = sorted(orders[0])
    if any(sorted(order) != arms for order in orders):
        raise ValueError("Unbalanced session arms")

    scripts = Path(__file__).resolve().parent
    report = dict(partition=partition, orders=orders, arms={}, pairs={})
    with tempfile.TemporaryDirectory() as scratch:
        pooled = {}
        for arm in arms:
            paths = [directory / f"{arm}-s{s}.jsonl" for s in range(1, len(orders)+1)]
            sessions = []
            for path in paths:
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                ids = {r["id"] for r in rows}
                keys = {(r["id"], r["n"], r["repeat"]) for r in rows}
                expected = {(q, n, i) for q in ids for n in sizes for i in range(rounds)}
                if (len(ids) != 20 or sum(q.startswith("apibank_") for q in ids) != 10
                        or len(rows) != len(keys) or keys != expected):
                    raise ValueError(f"Incomplete or duplicate requests in {path}")
                api8 = [r for r in rows if r["n"] == 8 and r["id"].startswith("apibank_")]
                sessions.append(latency(api8, 8))
            pooled[arm] = Path(scratch) / f"{arm}.jsonl"
            subprocess.run([sys.executable, str(scripts / "pool_runs.py"), str(pooled[arm]), *map(str, paths)],
                           check=True, stdout=subprocess.DEVNULL)
            rows = [json.loads(line) for line in pooled[arm].read_text().splitlines()]
            metrics = {}
            for n in sizes:
                for domain in ("all", "apibank", "metatool"):
                    group = [r for r in rows if r["n"] == n and
                             (domain == "all" or r["id"].startswith(domain + "_"))]
                    metrics[f"N{n}/{domain}"] = latency(group, n)
            report["arms"][arm] = dict(metrics=metrics, apibank_n8_by_session=sessions)
        for a, b in combinations(arms, 2):
            out = Path(scratch) / f"{a}-{b}.json"
            subprocess.run([sys.executable, str(scripts / "ab_compare.py"), str(pooled[a]), str(pooled[b]),
                            "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
            report["pairs"][f"{a}-{b}"] = json.loads(out.read_text())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = summarize(args.directory)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
