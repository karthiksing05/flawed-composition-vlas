#!/bin/bash
#SBATCH --job-name=rev_pr39_a
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr39_a_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr39_a_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero:/coc/flash10/ksingara3/robot/openpi/third_party/libero

cd "$REPO"
ARM=${ARM:?Must pass ARM}
LR=${LR:?Must pass LR}
SEED=${SEED:?Must pass SEED}
echo "=== PR39-A Frozen-Merger CL + Faithful KI arm=$ARM lr=$LR seed=$SEED start $(date) on $(hostname) ==="
$QWEN35_PY -u experiments/revival_r39_a_frozen_merger_and_faithful_ki.py --stage train_eval --arm "$ARM" --lr "$LR" --seed "$SEED" --steps 1500 --batch-size 8
echo "=== PR39-A COMPLETE arm=$ARM lr=$LR seed=$SEED $(date) ==="
