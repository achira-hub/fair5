#!/usr/bin/env bash
# Prints what the training setup needs to know about this computer. Changes nothing.
# Run it on the login node, and again inside a GPU job. No user names or host names are printed.
line() { printf '%-22s %s\n' "$1" "$2"; }
have() { command -v "$1" >/dev/null 2>&1; }

line "System" "$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown}") $(uname -m), glibc $(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9.]+$')"
line "CPU cores for me" "$(nproc 2>/dev/null || echo unknown)"
line "Memory" "$(free -g 2>/dev/null | awk '/Mem/{print $2" GB, "$7" GB free"}')"

if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,mig.mode.current --format=csv,noheader |
        while read -r gpu; do line "GPU" "$gpu"; done
    line "GPU slices (MIG)" "$(nvidia-smi -L | grep -c MIG-) visible"
    line "Newest CUDA possible" "$(nvidia-smi | grep -oE 'CUDA[A-Za-z ]*Version: *[0-9.]+' | grep -oE '[0-9.]+$')"
else
    line "GPU" "none here. Run this inside a GPU job too"
fi

if have sinfo; then
    line "Job system" "Slurm. GPU queues and time limits:"
    sinfo -h -o '  %P  limit %l  %G  %D nodes' | grep -i gpu | sort -u | head -20
else
    line "Job system" "no Slurm found"
fi

disk() { [ -n "$2" ] && [ -d "$2" ] && line "Free disk" "$(df -h "$2" | awk 'NR==2{print $4" of "$2}') in $1"; }
disk "the home folder" "$HOME"
disk "this folder" "$PWD"
disk "the SCRATCH folder" "${SCRATCH:-}"
have quota && quota -s 2>/dev/null | tail -n +3 | head -4

if curl -sfI -m 10 https://huggingface.co >/dev/null 2>&1; then line "Internet" "yes"; else line "Internet" "no (normal on GPU nodes)"; fi
line "uv" "$(uv --version 2>/dev/null || echo 'not installed')"
line "ffmpeg" "$(ffmpeg -version 2>/dev/null | head -1 | cut -d' ' -f3 || true)"
