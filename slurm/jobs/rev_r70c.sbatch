#!/bin/bash
#SBATCH --job-name=rev_r70c_sawyer
#SBATCH --partition=overcap
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70c_sawyer_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70c_sawyer_%j.err
set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
MW_PY=/coc/flash10/ksingara3/robot/metaworld/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cpu
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
echo "=== [PR70-C: Per-Task Sawyer 3-Axis Body Contract (5 Conditions x 3 Arms)] on $(hostname) $(date) ==="
"$MW_PY" -u experiments/revival_r70c_sawyer_body_clean.py --num-trials 10
echo "=== [PR70-C COMPLETE] $(date) ==="
