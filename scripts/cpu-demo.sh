#!/usr/bin/env bash
# Демо-прогон cpu-i5 после клона. Вызов: bash scripts/cpu-demo.sh [run|status]
set -euo pipefail

cd "$(dirname "$0")/.."
cd app

if command -v python3 >/dev/null 2>&1; then
    python3 -m bench.cpu_demo "$@"
else
    python -m bench.cpu_demo "$@"
fi
