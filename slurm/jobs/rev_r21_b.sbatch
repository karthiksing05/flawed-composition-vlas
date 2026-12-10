#!/bin/bash
#SBATCH --job-name=rev_pr21_b_f100
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=bishop,spd-13,gundam
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr21_b_f100_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr21_b_f100_%j.err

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
echo "[PR21-B] host=$(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) start=$(date -Iseconds)"
if [ ! -f "$REPO/results/revival/r21_unmirrored_audit/fresh100_visibility_audit.json" ]; then
  echo "[PR21-B] === STAGE 1: MUJOCO VISIBILITY AUDIT (SegmentationRenderEnv) ==="
  "$LIBERO_PY" experiments/revival_r21_unmirrored_audit.py --part b_vis
else
  echo "[PR21-B] === STAGE 1: REUSING COMPLETED fresh100_visibility_audit.json ==="
fi
echo "[PR21-B] === STAGE 2: UNMIRRORED FRESH_100 EXACT & PR15-PARSER EVAL ==="
"$SMOL_PY" experiments/revival_r21_unmirrored_audit.py --part b
echo "[PR21-B] finished=$(date -Iseconds)"
