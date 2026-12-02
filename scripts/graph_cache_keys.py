"""Count the CUDA graph cache lines of llama-server logs written with GGML_CUDA_GRAPH_DEBUG=1 and -lv 5.

usage: python3 -I graph_cache_keys.py DIR_OR_LOG...

For each log (each DIR/*.server.log, or each file given) it prints the new cache keys and how many are distinct, the
evictions of captured and uncaptured graphs, the CUDA graph captures (warmups, the one at server startup included),
the warmup resets, the padded rerank decodes and the padded decodes that failed and ran again without padding,
followed by the server's `rerank graph buckets` line. For example:

    GGML_CUDA_GRAPH_DEBUG=1 SERVER_ARGS="-np 32 -kvu -b 8192 -ub 2048 -lv 5" MODEL=model.gguf \\
        scripts/bench_server.sh SERVER runs/keys/name.jsonl 3 holdout
    python3 -I scripts/graph_cache_keys.py runs/keys
"""
import re
import sys
from pathlib import Path

NEW = re.compile(r"new CUDA graph key=([0-9a-f]{16})")
PAD = re.compile(r"rerank pad: off = .*, ok = (\d)")
BUCKETS = re.compile(r"rerank graph buckets: .*")


def count(path):
    new, evicted_captured, evicted_uncaptured, captures, resets, pads, failed = [], 0, 0, 0, 0, 0, 0
    buckets = "no rerank graph buckets line"
    with open(path, errors="replace") as f:
        for line in f:
            if m := NEW.search(line):
                new.append(m.group(1))
            elif "evicting CUDA graph key=" in line:
                if "(captured)" in line:
                    evicted_captured += 1
                else:
                    evicted_uncaptured += 1
            elif "CUDA graph warmup complete" in line:
                captures += 1
            elif "CUDA graph warmup reset" in line:
                resets += 1
            elif m := PAD.search(line):
                if m.group(1) == "1":
                    pads += 1
                else:
                    failed += 1
            elif buckets.startswith("no ") and (m := BUCKETS.search(line)):
                buckets = m.group(0)
    return (f"{path.name}: new keys {len(new)} ({len(set(new))} distinct), evicted captured {evicted_captured}, "
            f"evicted uncaptured {evicted_uncaptured}, warmups {captures}, warmup resets {resets}, "
            f"padded decodes {pads}" + (f" (and {failed} that failed)" if failed else "") + f"; {buckets}")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for arg in map(Path, sys.argv[1:]):
        for path in sorted(arg.glob("*.server.log")) if arg.is_dir() else [arg]:
            print(count(path))


if __name__ == "__main__":
    main()
