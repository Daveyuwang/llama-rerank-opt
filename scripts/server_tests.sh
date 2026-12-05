#!/usr/bin/env bash
# Run the rerank server tests of tools/server/tests/unit/test_rerank.py (by default the slow ones) against one
# llama-server and write a summary like results/tests/server-tests-*.txt: the pytest command, the hashes of the binary,
# of its shared libraries (if any) and of the test file, and pytest's summary lines. Exits with pytest's status.
# usage: scripts/server_tests.sh NAME LLAMA_SERVER [PYTEST_K_EXPR]
# NAME labels the run and names OUT/server-tests-NAME.txt. LLAMA_SERVER is the binary or a wrapper script that ends in
# 'exec BINARY "$@"'. PYTEST_K_EXPR selects tests (default: the tests of patches 0001 and 0002) and MARK the pytest
# markers (default slow). MARK= with an empty PYTEST_K_EXPR ('') runs the whole file, whose other tests load
# jina-reranker-v1-tiny-en.
# LLAMA_CPP_DIR is the patched tree whose tools/server/tests are copied and run, MODEL the Qwen3-Reranker-0.6B GGUF
# file and JINA_MODEL the jina-reranker-v1-tiny-en GGUF file (ggml-model-f16.gguf of
# ggml-org-dev/jina-reranker-v1-tiny-en-GGUF on Hugging Face).
# PYTEST is the pytest command (default pytest, may be several words such as "python3 -m pytest"), PORT the server port
# (default 8180, away from the benchmarks' 8090), OUT the summary directory (default results/tests), DESC the
# description of the server in the summary (default: the file name of LLAMA_SERVER).
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=platform.sh
. "$repo/scripts/platform.sh"
name=${1:?usage: server_tests.sh NAME LLAMA_SERVER [PYTEST_K_EXPR]}
server=${2:?usage: server_tests.sh NAME LLAMA_SERVER [PYTEST_K_EXPR]}
k=${3-shared_prefix or tokenize_query_once}
mark=${MARK-slow}
tests=${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR to the patched llama.cpp tree whose server tests to run}/tools/server/tests
[ -n "${MODEL:-}" ] || { echo "set MODEL to the Qwen3-Reranker-0.6B GGUF file" >&2; exit 1; }
out=${OUT:-$repo/results/tests}
port=${PORT:-8180}
server=$(cd "$(dirname "$server")" && pwd)/$(basename "$server")
model=$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")
jina=
if [ -n "${JINA_MODEL:-}" ]; then jina=$(cd "$(dirname "$JINA_MODEL")" && pwd)/$(basename "$JINA_MODEL"); fi

# A wrapper such as ~/rerank-final/bin/all sets the library path and execs the binary; the summary hashes the binary.
bin=$(server_binary "$server")
if [ ! -f "$bin" ]; then
    echo "$server names no binary: a wrapper must end in 'exec /path/to/llama-server \"\$@\"'" >&2
    exit 1
fi
digest=$(sha256 "$bin" | cut -d' ' -f1)
# A shared build (llama.cpp's default) keeps ggml, ggml-cuda and llama in libraries next to the binary.
libs=$(shared_libs_sha256 "$bin")
if [ -n "$libs" ]; then digest="$digest, shared libraries sha256 $libs"; fi
test_digest=$(sha256 "$tests/unit/test_rerank.py" | cut -d' ' -f1)

# An old server on the port would answer the tests' health check in place of the new one.
if curl -fs "http://127.0.0.1:$port/health" > /dev/null 2>&1; then
    echo "a server already answers on port $port; stop it or set PORT" >&2
    exit 1
fi

# The copy's conftest.py only stops the servers after each test: the upstream one downloads every preset model.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R "$tests/." "$work/"
rm -rf "$work/__pycache__" "$work/unit/__pycache__"
cat > "$work/conftest.py" << 'EOF'
# conftest.py without ServerPreset.load_all(), which downloads every preset model
import os
import pytest
from utils import ServerPreset, server_instances

# JINA_RERANKER_LOCAL_MODEL points the preset of the file's other rerank tests at a local model file
jina_model = os.environ.get("JINA_RERANKER_LOCAL_MODEL")
if jina_model:
    jina_reranker_tiny = ServerPreset.jina_reranker_tiny

    def local_jina_reranker_tiny():
        server = jina_reranker_tiny()
        server.model_file = jina_model
        server.model_hf_repo = None
        server.model_hf_file = None
        return server

    ServerPreset.jina_reranker_tiny = staticmethod(local_jina_reranker_tiny)


@pytest.fixture(scope="session", autouse=True)
def configure_worker_port():
    os.environ.setdefault("PORT", "8080")


@pytest.fixture(autouse=True)
def stop_server_after_each_test():
    yield
    for server in set(server_instances):
        server.stop()
EOF

# The full pytest output goes to stderr; the summary keeps the short test summary and the final count line, and is
# written only when pytest printed that count line, so a run that could not start leaves an earlier summary in place.
# COLUMNS keeps pytest from cutting the reason of a failed test off at 80 columns in the short summary.
status=0
cmd=pytest
sel=()
if [ -n "$mark" ]; then sel+=(-m "$mark"); cmd="$cmd -m $mark"; fi
if [ -n "$k" ]; then sel+=(-k "$k"); cmd="$cmd -k '$k'"; fi
# shellcheck disable=SC2086 # PYTEST may hold several words
(cd "$work" && COLUMNS=${COLUMNS:-250} PORT=$port LLAMA_SERVER_BIN_PATH="$server" \
    QWEN3_RERANKER_LOCAL_MODEL="$model" JINA_RERANKER_LOCAL_MODEL="$jina" SLOW_TESTS=1 \
    ${PYTEST:-pytest} ${sel[@]+"${sel[@]}"} unit/test_rerank.py -q -rfEs -p no:cacheprovider 2>&1) |
    tee "$work/pytest.log" >&2 || status=$?
count='^[0-9]+ [a-z]+.* in [0-9.]+s'
if ! grep -qE "$count" "$work/pytest.log"; then
    echo "pytest printed no count line (status $status); $out/server-tests-$name.txt was not written" >&2
    exit 1
fi
mkdir -p "$out"
{
    echo "$cmd unit/test_rerank.py -q -rfEs, server: $name (${DESC:-$(basename "$server")}," \
        "llama-server sha256 $digest, test_rerank.py sha256 $test_digest)"
    grep -E "^(FAILED|ERROR|SKIPPED) |$count" "$work/pytest.log"
} | tee "$out/server-tests-$name.txt"
exit "$status"
