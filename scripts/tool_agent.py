"""Ask a local tool-calling model about a media library, or benchmark the full request path."""
import argparse
import http.client
import json
import random
import time
from contextlib import ExitStack, closing
from pathlib import Path

from media_catalog import TASKS, TOOLS, WARMUP, execute, open_library, schema
from rerank_bench import request_scores, words


CATALOG = sorted(TOOLS)
SCHEMAS = {name: schema(name) for name in CATALOG}
DOCUMENTS = [json.dumps(SCHEMAS[name]["function"], separators=(",", ":")) for name in CATALOG]
TERMS = {name: words(name.replace("_", " ") + " " + TOOLS[name][1]) for name in CATALOG}


def shortlist(query, mode, reranker):
    if mode == "direct":
        return CATALOG
    if mode == "rerank":
        scores = dict(zip(CATALOG, request_scores(reranker, query, DOCUMENTS, False)))
    else:
        terms = words(query)
        scores = {name: len(terms & tokens) / len(terms | tokens) for name, tokens in TERMS.items()}
    return sorted(CATALOG, key=lambda name: (-scores[name], name))[:4]


def ask(db, planner, reranker, mode, query, cache_prompt):
    start = time.perf_counter()
    offered = shortlist(query, mode, reranker)
    selected = time.perf_counter()
    payload = {
        "messages": [{"role": "system", "content": "Use exactly one provided tool to answer about the media library."},
                     {"role": "user", "content": query}],
        "tools": [SCHEMAS[name] for name in offered], "tool_choice": "required",
        "temperature": 0, "seed": 48, "max_tokens": 128, "cache_prompt": cache_prompt,
    }
    planner.request("POST", "/v1/chat/completions", body=json.dumps(payload),
                    headers={"Content-Type": "application/json"})
    response = planner.getresponse()
    body = response.read()
    if response.status != 200:
        raise RuntimeError(f"Planner HTTP {response.status}: {body[:480]!r}")
    completion = json.loads(body)
    calls = completion["choices"][0]["message"].get("tool_calls") or []
    planned = time.perf_counter()
    name = None
    arguments = None
    answer = None
    error = None
    try:
        if len(calls) != 1:
            raise ValueError(f"Expected one tool call, received {len(calls)}")
        function = calls[0]["function"]
        name = function["name"]
        if name not in offered:
            raise ValueError(f"Unavailable tool: {name}")
        arguments = json.loads(function["arguments"])
        answer = execute(db, name, arguments)
    except (ValueError, KeyError, TypeError) as exc:
        error = str(exc)
    done = time.perf_counter()
    row = dict(offered=offered, tool=name, arguments=arguments, answer=answer, error=error,
               select_ms=(selected - start) * 1000, planner_ms=(planned - selected) * 1000,
               execute_ms=(done - planned) * 1000, total_ms=(done - start) * 1000,
               cache_prompt=cache_prompt, prompt_tokens=completion["usage"]["prompt_tokens"],
               completion_tokens=completion["usage"]["completion_tokens"])
    details = completion["usage"].get("prompt_tokens_details") or {}
    if "cached_tokens" in details:
        row["cached_tokens"] = details["cached_tokens"]
    elif cache_prompt:
        row["cached_tokens"] = completion["timings"]["cache_n"]
    return row


def benchmark(args, db, planner, reranker):
    if args.rounds < 1 or args.session < 1:
        raise ValueError("Session and rounds must be positive")
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        ask(db, planner, reranker, args.mode, WARMUP[1], args.cache_prompt)
        for repeat in range(args.rounds):
            tasks = TASKS.copy()
            random.Random(48 + 1000 * args.session + repeat).shuffle(tasks)
            for task, query, intended, value, expected in tasks:
                row = ask(db, planner, reranker, args.mode, query, args.cache_prompt)
                parameter = TOOLS[intended][0]
                supplied = (row["arguments"] or {}).get(parameter) if isinstance(row["arguments"], dict) else None
                passed = (row["tool"] == intended and isinstance(supplied, str) and
                          supplied.casefold() == value.casefold() and row["answer"] == expected)
                row.update(task=task, mode=args.mode, session=args.session, repeat=repeat,
                           offered_intended=intended in row["offered"], passed=passed)
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", help="instruction to execute (omit when using --out)")
    parser.add_argument("--mode", choices=["direct", "lexical", "rerank"], default="rerank")
    parser.add_argument("--cache-prompt", action="store_true", help="allow the planner to reuse its prompt prefix")
    parser.add_argument("--planner-port", type=int, default=8091)
    parser.add_argument("--reranker-port", type=int, default=8090)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--session", type=int, default=1)
    parser.add_argument("--out", type=Path, help="write one JSON line per benchmark task")
    args = parser.parse_args()
    if (args.query is None) == (args.out is None):
        parser.error("provide either one instruction or --out")
    with ExitStack() as stack:
        db = stack.enter_context(closing(open_library()))
        planner = stack.enter_context(closing(http.client.HTTPConnection("127.0.0.1", args.planner_port, timeout=120)))
        reranker = stack.enter_context(closing(http.client.HTTPConnection("127.0.0.1", args.reranker_port, timeout=120)))
        if args.out:
            benchmark(args, db, planner, reranker)
        else:
            print(json.dumps(ask(db, planner, reranker, args.mode, args.query, args.cache_prompt), indent=2))


if __name__ == "__main__":
    main()
