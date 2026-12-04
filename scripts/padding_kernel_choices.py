"""Which kernel choices 0007's padding changes, from the padded decodes of a debug server log (report section 2.7).

The log is a padding-on run of bench_server.sh with GGML_CUDA_GRAPH_DEBUG=1 and -lv 5, which logs one
"rerank pad: off = 0, n_tokens = N, n_bucket = B" line per padded decode; REQUESTS is the rerank_bench.py output of the
same run. The first lines belong to the warm-up round and are skipped, so that the rest pair one to one with REQUESTS.
For each request the script compares the unpadded size N with the padded size B under a model of the host-side launch
rules of the patched tree (b94959a with 0001 to 0007) on an RTX 5080 (84 SMs, sm_120):

- FA (fattn-common.cuh, MMA f16 kernel, head size 128, 8 KV heads): whether 0003's search for masked blocks runs
  (find_masked, 256 queries or more), 0004's choice between whole tiles and stream-k (n_kv <= 2 * queries and a tile
  efficiency of at least 75% of 2 blocks per SM, the stream-k grid of 168 in the Nsight Compute table), and the size of
  the stream-k grid. The K/V view is the size rounded up to a multiple of 256, which holds when the batch starts from an
  empty cache: requests sent one at a time whose prompt fits in one batch. The padded last batch of a prompt longer than
  the batch (held-out N=32 APIBank at -b 2048) follows cells of the previous batch, so its rows do not apply.
- MMQ (mmq.cuh, Q8_0 weights, 0.6B only): whole tiles or stream-k for the attention and FFN-down projections, and the
  fused FFN gate and up projection, which need a tile efficiency of at least 90% over 84 SMs.

The occupancy of 2 blocks per SM is measured for the 0.6B only and assumed for the 4B. Nothing here was run on a GPU:
the rows show which choices differ, not what they cost.

usage: python3 -I padding_kernel_choices.py SERVER_LOG REQUESTS.jsonl --model 0.6b|4b
"""
import argparse
import json
import math
import re
from collections import defaultdict

BUCKETS = (128, 192, 256, 384, 512, 768, 1024, 1536, 2048)
NSM = 84
FA_BLOCKS = 2 * NSM
KV_HEADS = 8
NBATCH_FA = 64
PAD = re.compile(r"rerank pad: off = \d+, n_tokens = (\d+), n_bucket = (\d+)")


def bucket(n):
    return next(b for b in BUCKETS if b >= n)


def fa(model, q):
    """FA launch choices for q queries over a K/V view of q rounded up to 256 cells."""
    n_kv = max(256, -(-q // 256) * 256)
    ncols2 = 2 if model == "0.6b" else 4  # Q heads per KV head
    ncols1 = next(c // ncols2 for c in (8, 16, 32, 64) if q <= c // ncols2 or c == 64)
    ntiles = -(-q // ncols1) * KV_HEADS
    waves = -(-ntiles // FA_BLOCKS)
    whole = n_kv <= 2 * q and 100 * ntiles // (FA_BLOCKS * waves) >= 75
    if whole:
        grid = ntiles
    else:
        raw = min(FA_BLOCKS, -(-n_kv // NBATCH_FA) * ntiles)
        rounded = raw // ntiles * ntiles
        grid = rounded if rounded and 100 * (raw - rounded) // raw <= 5 else raw
    return dict(find_masked=q >= 256, tiles="whole" if whole else "stream-k", grid=grid)


def mmq_efficiency(tiles):
    return 100 * tiles // (NSM * math.ceil(tiles / NSM))


def mmq(n):
    """MMQ choices of the 0.6B Q8_0 layers for n tokens (ceil(n / 128) column tiles, 128-row tiles)."""
    col_tiles = math.ceil(n / 128)
    choice = {name: "whole" if mmq_efficiency(col_tiles * rows // 128) >= 90 else "stream-k"
              for name, rows in (("attn_q", 2048), ("attn_k/v/output, ffn_down", 1024))}
    choice["ffn gate/up fused"] = mmq_efficiency(col_tiles * 3072 // 64) >= 90
    return choice


def changes(before, after):
    return [f"{key} {before[key]} -> {after[key]}" for key in before if before[key] != after[key]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log")
    parser.add_argument("requests")
    parser.add_argument("--model", choices=("0.6b", "4b"), required=True)
    args = parser.parse_args()
    with open(args.log, errors="replace") as handle:
        sizes = [(int(n), int(b)) for n, b in PAD.findall(handle.read())]
    with open(args.requests, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    warmup = len(sizes) - len(rows)
    if warmup < 0 or sizes[:warmup] != sizes[warmup:2 * warmup]:
        raise SystemExit(f"{len(sizes)} padded decodes do not pair with {len(rows)} requests after a warm-up round")
    for n, b in sizes:
        if bucket(n) != b:
            raise SystemExit(f"logged bucket {b} for {n} tokens, expected {bucket(n)}")

    scopes = defaultdict(lambda: defaultdict(set))
    for row, (n, b) in zip(rows, sizes[warmup:]):
        domain = "MetaTool" if row["id"].startswith("metatool") else "APIBank"
        scopes[(row["n"], domain)][row["id"]].add((n, b))
    # a query counts under the first kind that changes in any of its rounds: tiles, then find_masked, then the grid
    print(f"FA choices, {args.model}: queries whose padded and unpadded sizes differ, by the choice that changes")
    for (n_docs, domain), queries in sorted(scopes.items()):
        kinds, lines = defaultdict(int), []
        for query, pairs in sorted(queries.items()):
            diffs = {(n, b): changes(fa(args.model, n), fa(args.model, b)) for n, b in sorted(pairs)}
            found = {key.split()[0] for diff in diffs.values() for key in diff}
            kind = next((k for k in ("tiles", "find_masked", "grid") if k in found), None)
            if kind:
                kinds[kind] += 1
                lines.append(f"  {query}: " + "; ".join(f"{n} -> {b}: {', '.join(d)}" for (n, b), d in diffs.items() if d))
        summary = ", ".join(f"{kind} {kinds[kind]}" for kind in ("tiles", "find_masked", "grid") if kinds[kind])
        print(f"N={n_docs} {domain} ({len(queries)} queries): {summary or 'none'}")
        print("\n".join(lines))
    if args.model == "0.6b":
        distinct = sorted({n for n, _ in sizes})
        print("MMQ choices, 0.6b: padded sizes that change one")
        flips = 0
        for n in distinct:
            diff = changes(mmq(n), mmq(bucket(n)))
            if diff:
                flips += 1
                print(f"  {n} -> {bucket(n)}: {', '.join(diff)}")
        print(f"{flips} of {len(distinct)} distinct padded sizes")


if __name__ == "__main__":
    main()
