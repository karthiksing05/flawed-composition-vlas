#!/bin/bash
#SBATCH --job-name=rev_pr41_b
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr41_b_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr41_b_%j.err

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
export PYTHONPATH=$REPO:$REPO/experiments:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

cd "$REPO"
ARM=${ARM:?Must pass ARM}
LR=${LR:?Must pass LR}
SEED=${SEED:?Must pass SEED}
echo "=== PR41-B JSON-Dose-Matched arm=$ARM lr=$LR seed=$SEED start $(date) on $(hostname) ==="
$QWEN35_PY -u experiments/revival_r41_b_jsondose_matched.py --stage run --arm "$ARM" --lr "$LR" --seed "$SEED"
echo "=== PR41-B COMPLETE arm=$ARM lr=$LR seed=$SEED $(date) ==="
