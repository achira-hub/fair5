#!/usr/bin/env bash
# Downloads the two models (about 21.5 GB) at fixed versions. Needs internet.
#   ./vla download               both models, for training
#   ./vla download run           only what trained models need to run (about 7 GB)
# First accept both licences in the browser and log in once with: .venv/bin/hf auth login
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

mkdir -p "$VLA_STORAGE/models"
[ -e models ] || ln -s "$VLA_STORAGE/models" models

# The programs ask for these two by name only, and then use what is noted here as the main version.
words() { # repository, version, files...
    local repository=$1 version=$2
    shift 2
    .venv/bin/hf download "$repository" --revision "$version" "$@" || return 1
    local notes="$HF_HOME/hub/models--${repository/\//--}/refs"
    mkdir -p "$notes" && printf %s "$version" >"$notes/main"
}

# Small tokenizer files first, because these two need an accepted licence.
if ! words google/paligemma-3b-pt-224 35e4f46485b4d07967e7e9935bc3786aad50687c \
    --include '*.json' --include 'tokenizer.model' ||
    ! words nvidia/Cosmos-Reason2-2B 9ce19a195e423419c349abfc86fd07178b230561 \
        --include '*.json' --include 'merges.txt'; then
    echo
    echo "This did not work. Did you do both of these?"
    echo "  1. Accept the licence on both pages, logged in to Hugging Face:"
    echo "     https://huggingface.co/google/paligemma-3b-pt-224"
    echo "     https://huggingface.co/nvidia/Cosmos-Reason2-2B"
    echo "  2. Log in here once: .venv/bin/hf auth login"
    exit 1
fi

.venv/bin/hf download nvidia/GR00T-N1.7-3B \
    --revision 373d34e2723d928870157d07dc216a19a624b5bb --local-dir models/GR00T-N1.7-3B \
    --include '*.safetensors' --include '*.json' --include 'LICENSE' --include 'NOTICE'
if [ "${1:-}" = run ]; then
    echo "Done. This computer can now run trained models. Next: copy one into the folder runs"
    exit 0
fi
.venv/bin/hf download lerobot/pi05_base \
    --revision 22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0 --local-dir models/pi05_base
echo "Done. The GPU jobs now work without internet. Next: ./vla selftest pi05"
