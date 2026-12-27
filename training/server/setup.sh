#!/usr/bin/env bash
# Installs everything into this folder and $VLA_STORAGE. Needs internet, but no admin rights.
#   ./vla setup          for NVIDIA driver 525 or newer
#   ./vla setup cu118    for an older driver
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

build="${1:-cu126}"
versions="server/requirements-$build.txt"
[ -f "$versions" ] || { echo "There is no '$build'. Use cu126, or cu118 for an old driver"; exit 1; }
command -v uv >/dev/null || { echo "uv is missing. See https://docs.astral.sh/uv/ (it installs into your home folder)"; exit 1; }

mkdir -p "$VLA_STORAGE"
uv venv --python 3.12 --allow-existing .venv
# Exactly the versions of the list. A file with another checksum is refused.
uv pip install --torch-backend "$build" --require-hashes -r "$versions"
uv pip install --no-deps --build-constraints server/build.txt -e .
.venv/bin/python -c "import torch; print('PyTorch', torch.__version__, '| CUDA build', torch.version.cuda)"
echo "Installed. Next: ./vla download"
