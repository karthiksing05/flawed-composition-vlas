#!/bin/bash
#SBATCH --job-name=rev_pr20_abl_f100
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=bishop,spd-13
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr20_abl_f100_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr20_abl_f100_%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

REPO="/nethome/ksingara3/flash/flawed-composition-vlas"
LIBERO_PY="/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python"
SMOL_PY="/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python"

cd "$REPO"
echo "[PR20] host=$(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) start=$(date -Iseconds)"
echo "[PR20] === STAGE 1: RENDER 200 FRESH_100 512px RESET FRAMES (4 WORKERS) ==="
"$LIBERO_PY" experiments/revival_r20_ablation_and_fresh100.py --stage render --workers 4
echo "[PR20] === STAGE 2: PART A ABLATION + PART B FRESH_100 UNPRIVILEGED EVAL ==="
"$SMOL_PY" experiments/revival_r20_ablation_and_fresh100.py --stage eval
echo "[PR20] finished=$(date -Iseconds)"
