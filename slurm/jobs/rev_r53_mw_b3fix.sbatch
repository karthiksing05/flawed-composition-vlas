#!/bin/bash
#SBATCH --job-name=rev_r53_mw_fix
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r53_mw_fix_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r53_mw_fix_%j.err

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
rm -rf results/revival/r53_metaworld_vf_rua/vf_rua__intact results/revival/r53_metaworld_vf_rua/vf_rua__b3_slow
echo "=== PR53-MW Re-eval intact + b3_slow with 6-step steady-state C_kin + PR48-B scaling on $(hostname) $(date) ==="
$MW_PY -u experiments/revival_r53_metaworld_vf_rua.py --stage eval_mw --mode intact --use_vf_rua
$MW_PY -u experiments/revival_r53_metaworld_vf_rua.py --stage eval_mw --mode b3_slow --use_vf_rua
echo "=== PR53-MW FIX COMPLETE $(date) ==="
