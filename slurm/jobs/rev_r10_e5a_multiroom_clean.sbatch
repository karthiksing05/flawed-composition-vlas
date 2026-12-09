#!/bin/bash
#SBATCH --job-name=rev_r10_e5a
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/rev_r10_e5a_%j.log

set -euo pipefail
cd /nethome/ksingara3/flash/flawed-composition-vlas

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src

SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python

echo "=== PR10 E5a: CLEAN MULTI_ROOM_156 (REAL RGB-D NEGS, FOLDWISE OOS BIR, GRAYGUARD, CROSS-ROOM) ==="
$SMOL_PY experiments/revival_r10_e5a_multiroom_clean.py
echo "=== PR10 E5a COMPLETE ==="
