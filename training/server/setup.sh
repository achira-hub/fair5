#!/usr/bin/env bash
# Installs everything into this folder and $VLA_STORAGE. Needs internet, but no admin rights.
#   ./vla setup          for NVIDIA driver 525 or newer
#   ./vla setup cu118    for an older driver
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

build="${1:-cu126}"
command -v uv >/dev/null || { echo "uv is missing. See https://docs.astral.sh/uv/ (it installs into your home folder)"; exit 1; }

uv venv --python 3.12 --allow-existing .venv
uv export -q --frozen --no-dev --no-emit-project --no-hashes |
    grep -vE '^(torch|torchvision|torchcodec|nvidia-|cuda-|triton)' >"$VLA_STORAGE/requirements.txt"
uv pip install --torch-backend "$build" -r "$VLA_STORAGE/requirements.txt" torch torchvision torchcodec
uv pip install --no-deps -e .
.venv/bin/python -c "import torch; print('PyTorch', torch.__version__, '| CUDA build', torch.version.cuda)"
echo "Installed. Next: ./vla download"
