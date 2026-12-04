# Sourced by the scripts: helpers that work alike on Linux (CUDA or CPU) and macOS (Metal or CPU, /bin/bash 3.2). ncpu
# prints the number of CPUs. sha256 FILE... prints "HASH  FILE" lines, as sha256sum does. server_binary FILE prints the
# executable that FILE runs: FILE itself, or the BINARY of a wrapper script that ends in 'exec BINARY "$@"' (one that
# sets LD_LIBRARY_PATH, say), and nothing for a script without such a line. server_sha256 FILE... is sha256 plus, after
# each wrapper, an indented "  runs HASH  BINARY" line (or why the binary was not hashed), and, for a shared build
# (llama.cpp's default, which keeps ggml, its backends and llama in libraries next to the binary), an indented "  shared
# libraries sha256 HASH (N files)" line from shared_libs_sha256, so that settings.txt identifies the build and not only
# the wrapper or the small executable; the indented lines do not look like sha256sum output to the summaries that read
# the hash lines in order. shared_libs_sha256 BINARY prints the sha256 of the "HASH  NAME" lines of the lib*.so* and
# lib*.dylib files next to BINARY and their count, or nothing when there are none. host_info prints the accelerator or
# host that settings.txt records; on a host with a working nvidia-smi it prints exactly the GPU lines of the recorded
# runs. default_backend prints the build backend for this OS. raise_open_files lifts macOS's low default limit on open
# files, which the open-loop clients and the server can reach under overload.

ncpu() {
    if [ "$(uname -s)" = Darwin ]; then
        sysctl -n hw.ncpu
    else
        nproc
    fi
}

sha256() {
    if command -v sha256sum > /dev/null 2>&1; then
        sha256sum "$@"
    else
        shasum -a 256 "$@"
    fi
}

server_binary() {
    if [ "$(head -c 2 "$1")" = "#!" ]; then
        sed -n 's/.*exec \([^ ]*\) "\$@".*/\1/p' "$1" | tail -n 1
    else
        echo "$1"
    fi
}

shared_libs_sha256() {
    local libs
    libs=$(find "$(dirname "$1")" -maxdepth 1 \( -name 'lib*.so*' -o -name 'lib*.dylib' \) | sort)
    [ -n "$libs" ] || return 0
    echo "$(echo "$libs" | while read -r lib; do
        echo "$(sha256 "$lib" | cut -d' ' -f1)  $(basename "$lib")"
    done | sha256 - | cut -d' ' -f1) ($(echo "$libs" | wc -l | tr -d ' ') files)"
}

server_sha256() {
    local file bin libs
    for file in "$@"; do
        sha256 "$file"
        bin=$(server_binary "$file")
        if [ -z "$bin" ]; then
            echo "  runs a binary that was not hashed: no 'exec BINARY \"\$@\"' line"
            continue
        elif [ "$bin" != "$file" ]; then
            if [ ! -f "$bin" ]; then
                echo "  runs $bin, which is not a file"
                continue
            fi
            echo "  runs $(sha256 "$bin")"
        fi
        libs=$(shared_libs_sha256 "$bin")
        if [ -n "$libs" ]; then echo "  shared libraries sha256 $libs"; fi
    done
}

# The callers run this inside set -e blocks, hence the "|| true" on the best-effort lines.
host_info() {
    # a failing nvidia-smi (no driver loaded) falls through to the next branches instead of failing the caller
    if command -v nvidia-smi > /dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    then
        :
    elif [ "$(uname -s)" = Darwin ]; then
        uname -srm
        sw_vers || true
        sysctl hw.model machdep.cpu.brand_string hw.memsize hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu \
            2> /dev/null || true
        # Only these lines: the full hardware report also holds the serial number, hardware UUID and provisioning UDID.
        system_profiler SPHardwareDataType SPDisplaysDataType 2> /dev/null |
            grep -E '(Model Name|Model Identifier|Chip|Total Number of Cores|Memory|Metal Support):' || true
        pmset -g batt 2> /dev/null | head -n 1 || true
        pmset -g 2> /dev/null | grep -i powermode || true
    else
        uname -srm
        lscpu 2> /dev/null | grep -E '^(Model name|CPU\(s\)):' || true
        grep MemTotal /proc/meminfo || true
    fi
}

default_backend() {
    if [ "$(uname -s)" = Darwin ]; then echo metal; else echo cuda; fi
}

raise_open_files() {
    [ "$(uname -s)" = Darwin ] || return 0
    local soft
    soft=$(ulimit -Sn)
    if [ "$soft" != unlimited ] && [ "$soft" -lt 4096 ]; then
        ulimit -Sn 4096 2> /dev/null || true
    fi
}
