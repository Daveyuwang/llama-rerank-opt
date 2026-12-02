"""Accuracy of a candidate rerank_bench.py run against a reference run, for example quantized weights or KV cache
against F16.

Each run is a JSONL file from rerank_bench.py or pool_runs.py, one row per request. The rounds of each (query, N)
are reduced first: the median score of every candidate and the mean nDCG@10. The runs may therefore come from
different sessions, platforms and numbers of rounds. They are matched by (query, N, candidate); only the (query, N)
present in both runs are compared, and both must have scored the same candidates.

For each N, over all queries and per domain (the prefix of the query id), it reports top-1 agreement over queries
and every top-1 flip with the reference's margin in logit space between its own top candidate and the candidate
run's top candidate. A flip is decisive when that margin is at least --tie-logit, and a near tie otherwise. It also
reports the largest and P95 absolute difference of score and logit over matched (query, N, candidate), the mean
nDCG@10 change with a 95% interval from a bootstrap over queries, and the mean and smallest Kendall tau-b between the
two rankings of a query. The noise floor is the reference's own run: the largest and P95 range of a candidate's score
and logit over the reference rounds, and how many queries change their top-1 between those rounds.

usage: python3 -I quant_compare.py REF.jsonl CAND.jsonl [--out result.json] [--tie-logit 0.5] [--boot 2000]
"""
import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

EPS = 1e-7  # float32 sigmoid scores reach 0 and 1; clamp them before the logit


def logit(score):
    score = min(max(score, EPS), 1 - EPS)
    return math.log(score / (1 - score))


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * 0.95) - 1]


def top(scores):
    return min(scores, key=lambda k: (-scores[k], k))  # ties go to the smaller id, as in rerank_bench.py


def load(path):
    """Per (query id, N): median score per candidate, mean nDCG@10, the per-round top-1 ids and the score ranges."""
    groups = defaultdict(list)
    hashes = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            groups[row["id"], row["n"]].append(row)
            hashes.add(row.get("workload_sha256"))
    if len(hashes) > 1:
        raise SystemExit(f"{path} mixes workload files: {sorted(map(str, hashes))}")
    reduced = {}
    for key, rows in groups.items():
        ids = sorted(rows[0]["scores"])
        if any(sorted(r["scores"]) != ids for r in rows):
            raise SystemExit(f"{path}: the rounds of {key} score different candidates")
        per_candidate = {c: [r["scores"][c] for r in rows] for c in ids}
        reduced[key] = dict(
            scores={c: statistics.median(v) for c, v in per_candidate.items()},
            ndcg=None if rows[0]["ndcg"] is None else statistics.fmean(r["ndcg"] for r in rows),
            tops={top(r["scores"]) for r in rows}, rounds=len(rows),
            spread=[(max(v) - min(v), logit(max(v)) - logit(min(v))) for v in per_candidate.values()]
            if len(rows) > 1 else [])
    return reduced, hashes


def kendall_tau_b(x, y):
    concordant = discordant = ties_x = ties_y = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denominator if denominator else None


def compare(ref, cand, keys, tie_logit, boot, rng):
    diffs, flips, taus, ndcg, spread = [], [], [], [], []
    for key in keys:
        a, b = ref[key]["scores"], cand[key]["scores"]
        if a.keys() != b.keys():
            raise SystemExit(f"{key}: the two runs score different candidates")
        ids = sorted(a)
        diffs += [(abs(a[c] - b[c]), abs(logit(a[c]) - logit(b[c]))) for c in ids]
        spread += ref[key]["spread"]
        if len(ids) > 1:
            tau = kendall_tau_b([a[c] for c in ids], [b[c] for c in ids])
            if tau is not None:
                taus.append(tau)
        if ref[key]["ndcg"] is not None:
            ndcg.append(cand[key]["ndcg"] - ref[key]["ndcg"])
        top_a, top_b = top(a), top(b)
        if top_a != top_b:
            margin = logit(a[top_a]) - logit(a[top_b])
            flips.append(dict(id=key[0], ref_top=top_a, cand_top=top_b, ref_margin_logit=margin,
                              decisive=margin >= tie_logit, ref_top_stable=len(ref[key]["tops"]) == 1,
                              ndcg_delta=None if ref[key]["ndcg"] is None else cand[key]["ndcg"] - ref[key]["ndcg"]))
    result = dict(
        queries=len(keys), pairs=len(diffs), top1_agreement=1 - len(flips) / len(keys),
        decisive_flips=sum(f["decisive"] for f in flips), flips=flips,
        max_abs_score_diff=max(d[0] for d in diffs), p95_abs_score_diff=p95([d[0] for d in diffs]),
        max_abs_logit_diff=max(d[1] for d in diffs), p95_abs_logit_diff=p95([d[1] for d in diffs]),
        ndcg_delta=None, ndcg_delta_ci=None,
        kendall_tau_b=statistics.fmean(taus) if taus else None, kendall_tau_b_min=min(taus) if taus else None,
        ref_rounds=min(ref[k]["rounds"] for k in keys), cand_rounds=min(cand[k]["rounds"] for k in keys),
        ref_unstable_top1=sum(len(ref[k]["tops"]) > 1 for k in keys),
        ref_max_abs_score_range=None, ref_p95_abs_score_range=None,
        ref_max_abs_logit_range=None, ref_p95_abs_logit_range=None)
    if spread:  # a reference with one round has no noise floor
        scores, logits = [s[0] for s in spread], [s[1] for s in spread]
        result.update(ref_max_abs_score_range=max(scores), ref_p95_abs_score_range=p95(scores),
                      ref_max_abs_logit_range=max(logits), ref_p95_abs_logit_range=p95(logits))
    if ndcg:  # N=1 has no ranking
        means = sorted(statistics.fmean(rng.choice(ndcg) for _ in ndcg) for _ in range(boot))
        result.update(ndcg_delta=statistics.fmean(ndcg),
                      ndcg_delta_ci=[means[int(0.025 * boot)], means[int(0.975 * boot) - 1]])
    return result


def fmt(value, spec):
    return "-" if value is None else format(value, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--tie-logit", type=float, default=0.5,
                        help="a top-1 flip is decisive when the reference margin is at least this many logits")
    args = parser.parse_args()
    ref, ref_hashes = load(args.reference)
    cand, cand_hashes = load(args.candidate)
    if len(ref_hashes | cand_hashes) != 1:
        raise SystemExit(f"runs come from different workload files: {sorted(map(str, ref_hashes | cand_hashes))}")
    common = sorted(ref.keys() & cand.keys())
    if not common:
        raise SystemExit("the runs have no (query, N) in common")
    report = dict(reference=str(args.reference), candidate=str(args.candidate), tie_logit=args.tie_logit,
                  missing_in_candidate=len(ref.keys() - cand.keys()), extra_in_candidate=len(cand.keys() - ref.keys()),
                  results={})
    print(f"ref  = {args.reference}\ncand = {args.candidate}")
    if report["missing_in_candidate"] or report["extra_in_candidate"]:
        print(f"compared {len(common)} (query, N); {report['missing_in_candidate']} only in the reference, "
              f"{report['extra_in_candidate']} only in the candidate")
    print(f"{'N':>3} {'scope':8} {'queries':>7} {'rounds':>6} {'top1':>5} {'flips':>5} {'decis.':>6} {'max|ds|':>7} "
          f"{'p95|ds|':>7} {'max|dlg|':>8} {'p95|dlg|':>8} {'dNDCG':>8} {'95% CI':>17} {'tau_b':>5} "
          f"{'ref max|ds|':>11} {'ref max|dlg|':>12} {'ref unstable':>12}")
    rng = random.Random(48)
    for n in sorted({k[1] for k in common}):
        for scope in ("all", "metatool", "apibank"):
            keys = [k for k in common if k[1] == n and scope in ("all", k[0].split("_", 1)[0])]
            if not keys:
                continue
            r = compare(ref, cand, keys, args.tie_logit, args.boot, rng)
            report["results"][f"N{n}/{scope}"] = r
            ci = "-" if r["ndcg_delta_ci"] is None else "[{:+.4f},{:+.4f}]".format(*r["ndcg_delta_ci"])
            rounds = f"{r['ref_rounds']}/{r['cand_rounds']}"
            print(f"{n:>3} {scope:8} {r['queries']:>7} {rounds:>6} {r['top1_agreement']:5.2f} {len(r['flips']):>5} "
                  f"{r['decisive_flips']:>6} {r['max_abs_score_diff']:7.4f} {r['p95_abs_score_diff']:7.4f} "
                  f"{r['max_abs_logit_diff']:8.3f} {r['p95_abs_logit_diff']:8.3f} {fmt(r['ndcg_delta'], '+8.4f'):>8} "
                  f"{ci:>17} {fmt(r['kendall_tau_b'], '5.3f'):>5} {fmt(r['ref_max_abs_score_range'], '11.4f'):>11} "
                  f"{fmt(r['ref_max_abs_logit_range'], '12.3f'):>12} {r['ref_unstable_top1']:>12}")
            if scope == "all":
                for f in r["flips"]:
                    print(f"      flip {f['id']}: {f['ref_top']} -> {f['cand_top']}, reference margin "
                          f"{f['ref_margin_logit']:.3f} logit, {'decisive' if f['decisive'] else 'near tie'}"
                          f"{'' if f['ref_top_stable'] else ', reference top-1 changes between its rounds'}")
    if args.out:
        with args.out.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)


if __name__ == "__main__":
    main()
