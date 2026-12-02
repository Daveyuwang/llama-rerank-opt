"""Write the llama-imatrix calibration text: every (query, candidate) prompt of the dev partition.

Each prompt is the Qwen3-Reranker template of rerank_bench.py with the query and the document filled in one pass, as
llama-server formats a rerank prompt, so the special tokens match when llama-imatrix runs with --parse-special. The
prompts are concatenated in a fixed shuffled order (seed 48), which mixes domains and queries within the chunks that
llama-imatrix cuts from the text. Only the dev partition is used: accuracy is measured on the holdout partition. The
two partitions share no query, but they share candidate documents.

usage: python3 -B make_calibration.py CASES.jsonl NEW_OUT.txt
"""
import random
import sys
from collections import Counter

from rerank_bench import QWEN3_TEMPLATE, read_cases


def fill(template, query, document):
    """Replace {query} and {document} in one pass, so a placeholder inside the query text stays literal."""
    out, i = [], 0
    while i < len(template):
        if template.startswith("{query}", i):
            out.append(query)
            i += len("{query}")
        elif template.startswith("{document}", i):
            out.append(document)
            i += len("{document}")
        else:
            out.append(template[i])
            i += 1
    return "".join(out)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    cases, digest = read_cases(sys.argv[1], "dev")
    prompts = [fill(QWEN3_TEMPLATE, case["query"], doc["text"]) for case in cases for doc in case["candidates"]]
    random.Random(48).shuffle(prompts)
    text = "".join(prompts)
    with open(sys.argv[2], "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    domains = Counter(case["domain"] for case in cases)
    print(f"dev cases {len(cases)} ({', '.join(f'{d} {k}' for d, k in sorted(domains.items()))}), "
          f"prompts {len(prompts)}, characters {len(text)}, bytes {len(text.encode('utf-8'))}")
    print(f"workload sha256 {digest}")


if __name__ == "__main__":
    main()
