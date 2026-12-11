#!/bin/bash
#SBATCH --job-name=rev_pr26_b
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr26_b_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr26_b_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=$REPO:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

cd "$REPO"
ARM=${ARM:-all}
echo "=== PR26-B Matched-Epoch SmolVLA + 603/604 Florence-2/X-VLA Swap (ARM=$ARM) start $(date) on $(hostname) ==="
"$SMOL_PY" -u experiments/revival_r26_b_matched_epoch_and_xvla.py --seeds 7,17,27 --arm "$ARM" --max_epochs 18
echo "=== PR26-B (ARM=$ARM) done $(date) ==="
