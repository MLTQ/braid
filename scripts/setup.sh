#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "[braid] Building single self-contained C++/CUDA + Qt6 binary..."
"$ROOT/desktop/bin/build"
echo "[braid] Built: $ROOT/desktop/build/braid"
echo "[braid] Run '$ROOT/desktop/bin/install' to install /usr/bin/braid + desktop entry."
