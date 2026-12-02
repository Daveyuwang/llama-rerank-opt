"""Check and summarize an edge_regression.sh directory, one row per configuration: completeness, accuracy against the
reference (quant_compare.py), latency (its own rows, and ab_compare.py against the reference), memory and power
(power_window.sh). Writes summary.json and summary.md and exits with status 1 if a check fails.

Checks: every configuration exited with status 0 and wrote cases x sizes x rounds rows, so no request failed; when
a power window ran, it exited with status 0 and power_summary.py found no problems (enough idle and loaded power
samples). For every configuration compared with the reference and each N of 8 and 32 that ran: top-1 agreement >=
--min-top1, decisive top-1 flips (reference margin of at least the tie threshold of quant_compare.py) <=
--max-decisive-flips, and mean nDCG@10 change >= --min-dndcg.

usage: python3 -B edge_summary.py OUT_DIR --cases CASES --partition holdout --sizes 1 8 32 --rounds 3
"""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from rerank_bench import read_cases


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latency(rows):
    by_n = defaultdict(list)
    for row in rows:
        by_n[row["n"]].append(row["ms"])
    return {str(n): dict(p50_ms=statistics.median(v), p95_ms=sorted(v)[math.ceil(len(v) * .95) - 1])
            for n, v in sorted(by_n.items())}


def fmt(value, spec):
    return "-" if value is None else format(value, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--partition", default="holdout")
    parser.add_argument("--sizes", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--tie-logit", type=float, default=0.5, help="the --tie-logit given to quant_compare.py")
    parser.add_argument("--min-top1", type=float, default=0.90)
    parser.add_argument("--max-decisive-flips", type=int, default=0)
    parser.add_argument("--min-dndcg", type=float, default=-0.03)
    args = parser.parse_args()
    out = args.out
    names = [line.split()[0] for line in (out / "configs.txt").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    # relative to OUT_DIR when the reference is one of the configurations, so the directory can be moved
    reference_text = (out / "reference.txt").read_text(encoding="utf-8").strip()
    reference = out / reference_text
    expected = len(read_cases(args.cases, args.partition)[0]) * len(args.sizes) * args.rounds
    gated = [n for n in (8, 32) if n in args.sizes]
    summary = dict(reference=reference_text, expected_rows=expected,
                   thresholds=dict(tie_logit=args.tie_logit, min_top1=args.min_top1,
                                   max_decisive_flips=args.max_decisive_flips, min_dndcg=args.min_dndcg), configs={})
    for name in names:
        run = out / f"{name}.jsonl"
        rows = read_rows(run)
        status = read_json(out / f"{name}.status")
        failures = []
        if status != 0 or len(rows) != expected:
            failures.append(f"incomplete: exit status {status}, {len(rows)} of {expected} rows")
        power_status = read_json(out / f"{name}.power.status")
        power = read_json(out / f"{name}.power" / "power.json")
        power_problems = list((power or {}).get("problems") or [])
        if power_status not in (None, 0) and not power_problems:
            power_problems.append(f"exit status {power_status}")
        if power_problems:
            failures.append("power window: " + "; ".join(power_problems))
        accuracy = read_json(out / f"acc-{name}.json")
        if run.resolve() != reference.resolve():
            results = (accuracy or {}).get("results", {})
            for n in gated:
                r = results.get(f"N{n}/all")
                if r is None:
                    failures.append(f"N={n}: no accuracy comparison with the reference")
                    continue
                if r["top1_agreement"] < args.min_top1:
                    failures.append(f"N={n}: top-1 agreement {r['top1_agreement']:.2f} < {args.min_top1}")
                if r["decisive_flips"] > args.max_decisive_flips:
                    failures.append(f"N={n}: {r['decisive_flips']} decisive top-1 flips > {args.max_decisive_flips}")
                if r["ndcg_delta"] is not None and r["ndcg_delta"] < args.min_dndcg:
                    failures.append(f"N={n}: nDCG@10 change {r['ndcg_delta']:+.4f} < {args.min_dndcg}")
        summary["configs"][name] = dict(status=status, rows=len(rows), passed=not failures, failures=failures,
                                        latency=latency(rows), accuracy=accuracy,
                                        ab=read_json(out / f"ab-{name}.json"), power=power)
    with (out / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    lines = [f"# Edge regression: {out.name}", "",
             f"Accuracy reference: `{reference_text}`. Checks for N = {' and '.join(map(str, gated))}: "
             f"top-1 agreement >= {args.min_top1}, decisive top-1 flips (reference margin >= {args.tie_logit} logit) "
             f"<= {args.max_decisive_flips}, nDCG@10 change >= {args.min_dndcg}; every request answered.",
             "Latency comes from one session per configuration in a fixed order; published latency claims need "
             "ab_holdout.sh. Power and energy are board power (NVIDIA) or CPU + GPU + ANE (macOS powermetrics), and "
             "the device memory delta is device-wide.", "",
             "| config | result | top-1 N8 / N32 | flips (decisive) | max abs dscore | dNDCG N8 / N32 | "
             "P50 / P95 N32 ms | P95 chg N32 | KV MiB | device delta or footprint MiB | W active | mJ/doc |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, c in summary["configs"].items():
        acc = (c["accuracy"] or {}).get("results", {})
        a8, a32 = acc.get("N8/all", {}), acc.get("N32/all", {})
        flips = "-" if not (a8 or a32) else "{} ({})".format(sum(len(a.get("flips", [])) for a in (a8, a32)),
                                                              sum(a.get("decisive_flips", 0) for a in (a8, a32)))
        max_ds = max((a["max_abs_score_diff"] for a in (a8, a32) if a), default=None)
        lat = c["latency"].get("32", {})
        ab = (c["ab"] or {}).get("N32/all", {})
        power = c["power"] or {}
        memory = power.get("memory", {})
        kv = ((memory.get("llama_buffers_mib") or {}).get("kv_summary") or {}).get("mib")
        device = memory.get("device_wide_delta_peak_mib", memory.get("footprint_peak_mib"))
        lines.append(
            f"| {name} | {'pass' if c['passed'] else 'FAIL'} | {fmt(a8.get('top1_agreement'), '.2f')} / "
            f"{fmt(a32.get('top1_agreement'), '.2f')} | {flips} | {fmt(max_ds, '.4f')} | "
            f"{fmt(a8.get('ndcg_delta'), '+.4f')} / {fmt(a32.get('ndcg_delta'), '+.4f')} | "
            f"{fmt(lat.get('p50_ms'), '.1f')} / {fmt(lat.get('p95_ms'), '.1f')} | "
            f"{fmt(ab.get('p95_change'), '+.1%')} | "
            f"{fmt(kv, '.0f')} | {fmt(device, '.0f')} | {fmt(power.get('p_active_w'), '.1f')} | "
            f"{fmt(power.get('mj_per_document'), '.1f')} |")
    failed = [(name, c["failures"]) for name, c in summary["configs"].items() if c["failures"]]
    if failed:
        lines += ["", "## Failed checks", ""] + [f"- {name}: {'; '.join(f)}" for name, f in failed]
    with (out / "summary.md").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
