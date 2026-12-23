#!/usr/bin/env bash
# Runs one command on the GPU. ./vla starts it for you, as a Slurm job if there is a queue.
#
# Your university may need other values here. Ask for its GPU queue name and time limit. To use the
# last two lines, remove one # and write the name.
#SBATCH --job-name=vla-fr5
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.log
##SBATCH --partition=YOUR_GPU_QUEUE
##SBATCH --account=YOUR_PROJECT
set -euo pipefail
# Slurm runs a copy of this script from another folder, so go back to where sbatch was called.
[ -n "${SLURM_SUBMIT_DIR:-}" ] && cd "$SLURM_SUBMIT_DIR"
[ -f server/env.sh ] || { echo "Go to the training folder and use ./vla"; exit 1; }
source server/env.sh

.venv/bin/python -c "
import sys, torch
if not torch.cuda.is_available():
    sys.exit('PyTorch sees no GPU, and this command needs one. Look at ./vla info. If a GPU is there, '
             'the NVIDIA driver may be too old: try ./vla setup cu118')
free, total = (x / 2**30 for x in torch.cuda.mem_get_info())
print(f'{torch.cuda.get_device_name()}: {free:.1f} of {total:.1f} GB free')
if free < 0.9 * total: print('WARNING: another program is using this GPU')
"
exec .venv/bin/vla-fr5-train "$@"
