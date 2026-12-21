#!/bin/bash
#SBATCH --job-name=rev_pr50_aprep
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr50_aprep_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr50_aprep_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
LIBERO_PY=$ROBOT/examples/libero/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
echo "=== PR50-A Stage 1: Prepare Disjoint Manifest & Render CRN 512px Frames on $(hostname) $(date) ==="
$LIBERO_PY -u experiments/revival_r50_a_unified_vf_rua.py --stage prepare_manifest
echo "=== PR50-A Stage 2: Extract DINOv2-Large@448 Features $(date) ==="
$SMOL_PY -u experiments/revival_r50_a_unified_vf_rua.py --stage extract_dino
echo "=== PR50-A Stage 3: Extract Qwen3.5-4B (L8/L16/L32) & Train Disjoint Verifiers $(date) ==="
$QWEN35_PY -u experiments/revival_r50_a_unified_vf_rua.py --stage extract_qwen_and_train
echo "=== PR50-A PREP COMPLETE $(date) ==="
