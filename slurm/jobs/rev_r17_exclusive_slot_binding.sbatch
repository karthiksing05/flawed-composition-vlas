#!/bin/bash
#SBATCH --job-name=rev_r17_esb
#SBATCH --partition=tail-lab
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/rev_r17_esb_%j.log

set -euo pipefail
cd /nethome/ksingara3/flash/flawed-composition-vlas

export PYTHONUNBUFFERED=1
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python

echo "=== PR17: EXCLUSIVE SLOT BINDING (P2 PURITY) AGAINST VISUAL ROLE ALIASING ==="
$SMOL_PY experiments/revival_r17_exclusive_slot_binding.py
echo "=== PR17 COMPLETE ==="
