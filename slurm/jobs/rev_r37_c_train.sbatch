#!/bin/bash
#SBATCH --job-name=rev_pr37_ct
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr37_ct_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr37_ct_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments:/coc/flash10/ksingara3/robot/openpi/src

cd "$REPO"
SEED=${SEED:?Must pass SEED}
ARM=${ARM:?Must pass ARM}
echo "=== PR37-C Train arm=$ARM seed=$SEED start $(date) on $(hostname) ==="
$SMOL_PY -u experiments/revival_r37_c_olora_moderate_and_t55.py --stage train --arm "$ARM" --seed "$SEED"
echo "=== PR37-C TRAIN arm=$ARM seed=$SEED COMPLETE $(date) ==="
