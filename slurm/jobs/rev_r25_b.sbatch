#!/bin/bash
#SBATCH --job-name=rev_pr25_b
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr25_b_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr25_b_%j.err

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
MAX_EPOCHS=${MAX_EPOCHS:-10}
echo "=== PR25-B Causal BC Entanglement Refusal Audit (ARM=$ARM MAX_EPOCHS=$MAX_EPOCHS) start $(date) on $(hostname) ==="
"$SMOL_PY" -u experiments/revival_r25_b_entanglement_refusal.py --seeds 7,17,27 --arm "$ARM" --max_epochs "$MAX_EPOCHS"
echo "=== PR25-B (ARM=$ARM) done $(date) ==="
