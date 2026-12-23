# shellcheck shell=bash
# Settings shared by the server scripts. Used by them, not run directly.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

# University home folders are often small. Set VLA_STORAGE to a large disk, for example $SCRATCH/vla.
export VLA_STORAGE="${VLA_STORAGE:-$PWD}"
export HF_HOME="$VLA_STORAGE/cache/huggingface"
# The login of `hf auth login` stays in your private home folder, never on a shared disk.
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export UV_CACHE_DIR="$VLA_STORAGE/cache/uv"
export UV_PYTHON_INSTALL_DIR="$VLA_STORAGE/cache/python"
export TORCH_HOME="$VLA_STORAGE/cache/torch"
export TRACKIO_DIR="$VLA_STORAGE/cache/trackio"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
