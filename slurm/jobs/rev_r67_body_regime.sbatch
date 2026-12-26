#!/bin/bash
#SBATCH --job-name=rev_r67_body
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH --exclude=hal,jill,walle,asimo,c3po,johnny5,t1000,tars,vicki,neo,smith,ripl-s1,eva,kipp,gideon,chomps,friday,vincent,clank,bmo,flexo,bishop,olivaw,oppy,sky1,sky2,spd-13,claptrap,glados,sophon,zima
#SBATCH --cpus-per-task=2
#SBATCH --mem=36G
#SBATCH --time=00:25:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r67_body_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r67_body_%j.err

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
echo "=== [R67 Stage 1: Kinematic-vs-Impedance Body Regime Contract] on $(hostname) $(date) ==="
"$MW_PY" -u experiments/revival_r67_unified_epistemic_contracts.py --stage body_regime_mw
echo "=== [R67 STAGE 1 COMPLETE] $(date) ==="
