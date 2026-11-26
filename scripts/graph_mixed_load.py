"""Replay both held-out request streams on a shared clock. Write one row per scheduled request."""
import argparse
import hashlib
import http.client
import json
import threading
import time
from pathlib import Path

from openloop import load_cases, poisson_arrivals
from rerank_bench import request_scores


def run(args):
    cases = load_cases(args.cases, "holdout")
    prompts = {}
    digests = {}
    arrivals = []
    for n, rate in [(8, args.rate8), (32, 2)]:
        for case in cases:
            docs = [case["candidates"][j]["text"] for j in case["orders"][str(n)]]
            prompts[n, case["id"]] = (case["query"], docs)
            if args.record_scores or args.schedule_only:
                payload = json.dumps([case["query"], docs], ensure_ascii=False, separators=(",", ":"))
                digests[n, case["id"]] = hashlib.sha256(payload.encode()).hexdigest()
        for i, t in enumerate(poisson_arrivals(rate, args.seconds, args.seed)):
            arrivals.append((t, n, cases[i % len(cases)]["id"]))
    arrivals.sort()
    if args.schedule_only:
        with args.out.open("x", encoding="utf-8") as output:
            for i, (t, n, query_id) in enumerate(arrivals):
                row = dict(arrival=i, scheduled_s=t, n=n, id=query_id, payload_sha256=digests[n, query_id])
                print(json.dumps(row), file=output)
        return
    rows = [None] * len(arrivals)

    def send(i, scheduled, n, query_id):
        dispatched = time.perf_counter() - origin
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=300)
        error = None
        scores = None
        try:
            query, docs = prompts[n, query_id]
            scores = request_scores(conn, query, docs, False)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            conn.close()
        rows[i] = dict(n=n, id=query_id, scheduled_s=scheduled, dispatched_s=dispatched,
                       finished_s=time.perf_counter() - origin, error=error)
        if args.record_scores:
            rows[i].update(arrival=i, payload_sha256=digests[n, query_id], scores=scores)

    with args.out.open("x", encoding="utf-8") as output:
        threads = []
        origin = time.perf_counter()
        for i, (t, n, query_id) in enumerate(arrivals):
            delay = origin + t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            thread = threading.Thread(target=send, args=(i, t, n, query_id))
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
        for row in rows:
            if row is None:
                raise RuntimeError("A scheduled request has no completion record")
            output.write(json.dumps(row, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--rate8", type=int, choices=(8, 30, 40), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--out", type=Path, required=True)
    evidence = parser.add_mutually_exclusive_group()
    evidence.add_argument("--record-scores", action="store_true", help="save request identities and candidate scores")
    evidence.add_argument("--schedule-only", action="store_true", help="write the expected arrivals without sending requests")
    run(parser.parse_args())
