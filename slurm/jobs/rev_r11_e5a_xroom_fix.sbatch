#!/bin/bash
#SBATCH --job-name=rev_r11_b_xrm
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=logs/rev_r11_b_xrm_%j.log

set -euo pipefail
cd /nethome/ksingara3/flash/flawed-composition-vlas

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src

SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python

echo "=== PR11-B: CORRECTED ENTITY-DISJOINT CROSS-ROOM NEGATIVE CONTROL ==="
$SMOL_PY experiments/revival_r11_e5a_xroom_fix.py
echo "=== PR11-B COMPLETE ==="
