#!/bin/bash
#SBATCH --job-name=rev_pr48_a
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --nodelist=dynamics
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr48_a_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr48_a_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
LIBERO_PY=$ROBOT/examples/libero/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
echo "=== PR48-A Stage 1: Native 512x512 Render on $(hostname) $(date) ==="
$LIBERO_PY -u experiments/revival_r48_a_native512_layer_probes.py --stage render
echo "=== PR48-A Stage 2: Native-512 Patch/Token Parity & 5-Depth Linear+MLP Probes $(date) ==="
$QWEN35_PY -u experiments/revival_r48_a_native512_layer_probes.py --stage all
echo "=== PR48-A COMPLETE $(date) ==="
