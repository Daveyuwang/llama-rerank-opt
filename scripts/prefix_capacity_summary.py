"""Pair stock and patch 0001 results against the planned mixed-request schedule."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from openloop import poisson_arrivals


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_schedule(directory):
    schedule = read_rows(directory / "schedule.jsonl")
    times = sorted((t, n) for rate, n in [(8, 8), (2, 32)] for t in poisson_arrivals(rate, 20, 48))
    if [(r["arrival"], r["scheduled_s"], r["n"]) for r in schedule] != [
        (i, t, n) for i, (t, n) in enumerate(times)
    ]:
        raise ValueError("Incomplete or changed arrival schedule")
    payloads = {}
    for r in schedule:
        key = (r["id"], r["n"])
        digest = r["payload_sha256"]
        if not re.fullmatch("[a-f0-9]{64}", digest) or digest != payloads.setdefault(key, digest):
            raise ValueError(f"Inconsistent payload for {key}")
    return schedule


def load_run(directory, name, schedule, ctx):
    rows = read_rows(directory / f"{name}.jsonl")
    if len(rows) != len(schedule):
        raise ValueError(f"{name}: expected {len(schedule)} arrivals, found {len(rows)}")
    for row, expected in zip(rows, schedule):
        if any(row[k] != value for k, value in expected.items()):
            raise ValueError(f"{name}: schedule or payload mismatch at arrival {expected['arrival']}")
        if not (row["scheduled_s"] <= row["dispatched_s"] <= row["finished_s"] < math.inf):
            raise ValueError(f"{name}: inconsistent timestamps at arrival {expected['arrival']}")
        scores = row["scores"]
        if row["error"] is None:
            if not isinstance(scores, list) or len(scores) != row["n"] or not all(0 <= s <= 1 for s in scores):
                raise ValueError(f"{name}: invalid score vector at arrival {expected['arrival']}")
        elif not isinstance(row["error"], str) or not row["error"] or scores is not None:
            raise ValueError(f"{name}: inconsistent failure at arrival {expected['arrival']}")
    log = (directory / f"{name}.log").read_text(encoding="utf-8")
    if f"n_slots = 32, n_ctx_slot = {ctx}, kv_unified = 'true'" not in log:
        raise ValueError(f"{name}: server log does not confirm the requested cache")
    return rows, log.count("failed to find free space in the KV cache")


def compare(directory, patch):
    main, tight = directory / "main", directory / "tight"
    schedule = load_schedule(main)
    if load_schedule(tight) != schedule:
        raise ValueError("Tight-cache capture used different requests")
    patch_sha = hashlib.sha256(patch.read_bytes()).hexdigest()
    main_hashes = main_base = main_flags = None
    for group, capacities in [(main, ["normal", "pressure"]), (tight, ["tight"])]:
        order = []
        for session in (1, 2):
            sizes = capacities if session == 1 else list(reversed(capacities))
            builds = ["stock", "p0001"] if session == 1 else ["p0001", "stock"]
            order.extend(f"{size}-s{session}-{build}" for size in sizes for build in builds)
        if (group / "order.txt").read_text().splitlines() != order:
            raise ValueError(f"{group}: unexpected run order")
        settings = (group / "settings.txt").read_text()
        # five sha256sum lines in order (stock, patched, model, workload, patch); server_sha256 adds an indented
        # "  runs HASH  BINARY" line after each wrapper script, and a server's identity is the binary it runs
        hashes = re.findall(r"^([a-f0-9]{64})  .+$", settings, re.MULTILINE)
        runs = dict(re.findall(r"^([a-f0-9]{64})  .+\n  runs ([a-f0-9]{64})  ", settings, re.MULTILINE))
        servers = [runs.get(h, h) for h in hashes[:2]]
        if (len(hashes) != 5 or servers[0] == servers[1] or hashes[-1] != patch_sha
                or (main_hashes is not None and hashes + servers != main_hashes)):
            raise ValueError(f"{group}: inconsistent binaries, model, workload or patch")
        hashes = hashes + servers
        base = re.search(r"^base=([0-9a-f]{7,40})$", settings, re.MULTILINE)
        if base is None or (main_base is not None and base.group(1) != main_base):
            raise ValueError(f"{group}: missing or different base commit")
        if len(re.findall(rf"commit {base.group(1)[:7]}[0-9a-f]*(?:-dirty)?\)", settings)) != 2:
            raise ValueError(f"{group}: expected both binaries on the standalone patch base")
        flags = re.search(r"^flags=(.+)$", settings, re.MULTILINE)
        if flags is None or (main_flags is not None and flags.group(1) != main_flags):
            raise ValueError(f"{group}: missing or different llama-server flags")
        main_hashes, main_base, main_flags = hashes, base.group(1), flags.group(1)
    all_pairs = []
    summary = {}
    for capacity, ctx, group in [("normal", 32768, main), ("pressure", 4096, main), ("tight", 1024, tight)]:
        repeat_counts = Counter()
        sessions = {}
        for session in (1, 2):
            name = f"{capacity}-s{session}"
            stock, stock_retries = load_run(group, name + "-stock", schedule, ctx)
            patch, patch_retries = load_run(group, name + "-p0001", schedule, ctx)
            counts = dict(both_ok=0, stock_only_ok=0, p0001_only_ok=0, neither_ok=0)
            top1_same = 0
            max_delta = None
            for expected, a, b in zip(schedule, stock, patch):
                pair = dict(capacity=capacity, session=session, **expected,
                            stock_error=a["error"], p0001_error=b["error"])
                if a["error"] is None and b["error"] is None:
                    outcome = "both_ok"
                    left, right = a["scores"], b["scores"]
                    delta = max(abs(x - y) for x, y in zip(left, right))
                    max_delta = delta if max_delta is None else max(max_delta, delta)
                    pair.update(stock_top1=left.index(max(left)), p0001_top1=right.index(max(right)),
                                max_abs_score_delta=delta)
                    top1_same += pair["stock_top1"] == pair["p0001_top1"]
                elif a["error"] is None:
                    outcome = "stock_only_ok"
                elif b["error"] is None:
                    outcome = "p0001_only_ok"
                else:
                    outcome = "neither_ok"
                counts[outcome] += 1
                repeat_counts[expected["arrival"], outcome] += 1
                all_pairs.append(dict(**pair, outcome=outcome))
            sessions[str(session)] = dict(**counts, top1_same=top1_same, max_abs_score_delta=max_delta,
                                          kv_retry_messages=dict(stock=stock_retries, p0001=patch_retries))
        repeated = {outcome: [r["arrival"] for r in schedule if repeat_counts[r["arrival"], outcome] == 2]
                    for outcome in ("stock_only_ok", "p0001_only_ok")}
        summary[capacity] = dict(sessions=sessions, repeated_one_sided_arrivals=repeated)
    return all_pairs, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="extracted request traces and server logs")
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--patch", type=Path, help="the PREFIX_PATCH of the capture (default: upstream 0001)",
                        default=Path(__file__).resolve().parents[1] / "upstream/0001-server-rerank-shared-prefix.patch")
    args = parser.parse_args()
    pairs, summary = compare(args.directory, args.patch)
    args.output.mkdir()
    with (args.output / "pairs.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
        for row in pairs:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=handle)
    text = json.dumps(summary, indent=2, allow_nan=False)
    with (args.output / "summary.json").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
    print(text)
