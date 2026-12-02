#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"

if [ ! -d "$ROOT/kotodama" ]; then
    git clone --depth 1 https://github.com/anima-research/kotodama.git "$ROOT/kotodama"
fi

uv venv --python 3.12 "$ROOT/.venv"
uv pip install --python "$ROOT/.venv/bin/python" torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$ROOT/.venv/bin/python" \
    -r "$ROOT/kotodama/requirements-serve.txt" \
    liger-kernel safetensors pyyaml scipy einops tokenizers sentencepiece protobuf pymupdf
uv pip install --python "$ROOT/.venv/bin/python" --no-deps -e "$ROOT/kotodama"

"$ROOT/desktop/bin/build"
echo "Braid setup complete. Run ./desktop/build/braid (or ./desktop/bin/install on Arch/Omarchy)."
