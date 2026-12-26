#!/bin/bash
#SBATCH --job-name=rev_r64_mw
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r64_mw_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r64_mw_%j.err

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
echo "=== [R64 Meta-World 3-Axis + Dynamics] on $(hostname) $(date) ==="
"$MW_PY" -u experiments/revival_r64_anisotropic_and_dynamics.py --env metaworld --arms raw,iso1d,axis3d --perturbs aniso_gain,axis_invert,damping_5x,contact_shift
echo "=== [R64 MW COMPLETE] $(date) ==="
