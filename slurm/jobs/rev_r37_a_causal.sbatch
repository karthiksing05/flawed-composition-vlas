#!/bin/bash
#SBATCH --job-name=rev_pr37_acau
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:45:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr37_acau_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr37_acau_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments:/coc/flash10/ksingara3/robot/openpi/src

cd "$REPO"
ARM=${ARM:?Must pass ARM}
SEED=${SEED:?Must pass SEED}
echo "=== PR37-A Causal Same-Base Qwen3.5-4B arm=$ARM seed=$SEED start $(date) on $(hostname) ==="
$QWEN35_PY -u experiments/revival_r37_a_real_causal_coupling.py --stage causal --arm "$ARM" --seed "$SEED" --steps 1000 --batch-size 8
echo "=== PR37-A CAUSAL arm=$ARM seed=$SEED COMPLETE $(date) ==="
