#!/usr/bin/env bash
# TLC gate runner for dashi's TLA+ models: memory-capped + time-boxed
# (the standing dashi/tempura discipline -- this laptop is shared and
# unattended runs must never threaten the box).
#
# Usage:  ./run-tlc.sh <module> <cfg> [extra TLC args...]
# Example: ./run-tlc.sh DpStep DpStep.cfg
#
# TLC jar: ~/.local/share/tlaplus/tla2tools.jar (official release;
# download from https://github.com/tlaplus/tlaplus/releases if absent).

set -euo pipefail
cd "$(dirname "$0")"

JAR=${TLC_JAR:-$HOME/.local/share/tlaplus/tla2tools.jar}
WORKERS=${TLC_WORKERS:-4}
MEM_MAX=${TLC_MEM_MAX:-4G}
TIMEOUT_SECS=${TLC_TIMEOUT:-1800}

if [[ ! -f "$JAR" ]]; then
    echo "tla2tools.jar not found at $JAR (set TLC_JAR or install it)" >&2
    exit 1
fi

module=$1
cfg=$2
shift 2

exec systemd-run --user --quiet --pipe \
    -p MemoryMax=$MEM_MAX -p MemorySwapMax=0 \
    -p WorkingDirectory=$PWD \
    timeout "$TIMEOUT_SECS" \
    java -Xmx3g -cp "$JAR" tlc2.TLC -workers "$WORKERS" -config "$cfg" "$module" "$@"
