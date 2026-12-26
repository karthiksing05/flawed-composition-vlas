#!/bin/bash
#SBATCH --job-name=rev_r65a_wrist
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r65a_wrist_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r65a_wrist_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
echo "=== [R65A Stage 1: Render Passive + Active Wrist Frames] on $(hostname) $(date) ==="
"$LIBERO_PY" -u experiments/revival_r65_mid_episode_and_wrist.py --stage render_wrist

echo "=== [R65A Stage 2: Wrist-Fused + Uncertainty-Triggered Active Perception] $(date) ==="
"$QWEN35_PY" -u experiments/revival_r65_mid_episode_and_wrist.py --stage wrist_perceiver
echo "=== [R65A COMPLETE] $(date) ==="
