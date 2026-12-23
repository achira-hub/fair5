#!/usr/bin/env bash
# For whoever maintains this program: writes the lists that setup.sh installs from. Run it on any
# computer after a change of uv.lock, then test on a GPU before anybody else uses the new lists.
#
# uv.lock itself cannot be used there, because PyTorch for an NVIDIA driver comes from PyTorch's own
# server, in a version of its own.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
for build in cu126 cu118; do
    {
        uv export -q --frozen --no-dev --no-emit-project --no-hashes --no-annotate --no-header |
            grep -vE '^(torch|torchvision|torchcodec|nvidia-|cuda-|triton)'
        printf '%s\n' torch torchvision torchcodec
    } | uv pip compile -q - --torch-backend "$build" --python-version 3.12 \
        --python-platform x86_64-manylinux_2_28 --generate-hashes --no-annotate \
        --custom-compile-command "server/pin.sh" -o "server/requirements-$build.txt"
done
