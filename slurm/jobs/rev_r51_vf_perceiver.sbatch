#!/bin/bash
#SBATCH --job-name=rev_pr51_vfp
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=36G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr51_vfp_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr51_vfp_%j.err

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
echo "=== PR51 Stage 1: Render Disjoint LIBERO-90 Pretrain + 4-Suite Eval on $(hostname) $(date) ==="
$LIBERO_PY -u experiments/revival_r51_vf_perceiver_pretrain.py --stage prepare_and_render
echo "=== PR51 Stage 2: Extract DINOv2-Large@448 Features $(date) ==="
$SMOL_PY -u experiments/revival_r51_vf_perceiver_pretrain.py --stage extract_dino
echo "=== PR51 Stage 3: Extract Qwen3.5-4B & Pretrain Multi-Depth VF-Perceiver $(date) ==="
$QWEN35_PY -u experiments/revival_r51_vf_perceiver_pretrain.py --stage extract_qwen_and_pretrain
echo "=== PR51 COMPLETE $(date) ==="
