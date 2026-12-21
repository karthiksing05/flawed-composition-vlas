#!/bin/bash
#SBATCH --job-name=rev_pr50_b
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-5%4
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr50_b_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr50_b_%A_%a.err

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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$REPO:$REPO/experiments:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

cd "$REPO"
ARMS=(l1_0sem_frozen_l8 l1_0sem_frozen_l8 l1_0sem_frozen_l8 l1_100sem_frozen_l8 l1_100sem_frozen_l8 l1_100sem_frozen_l8)
SEEDS=(11 22 33 11 22 33)
IDX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
ARM=${ARMS[$IDX]}
SEED=${SEEDS[$IDX]}

echo "=== PR50-B Early-Layer L8 VLA arm=$ARM seed=$SEED on $(hostname) $(date) ==="
$QWEN35_PY -u experiments/revival_r50_b_early_layer_vla.py --stage run --arm "$ARM" --seed "$SEED"
echo "=== PR50-B COMPLETE arm=$ARM seed=$SEED $(date) ==="
