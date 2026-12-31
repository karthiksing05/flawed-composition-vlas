#!/bin/bash
#SBATCH --job-name=rev_r72d_simp2
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r72d_simp2_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r72d_simp2_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
cd /nethome/ksingara3/flash/flawed-composition-vlas

SIMP_PY=/coc/flash10/ksingara3/robot/simpler/.venv_pi0/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

echo "=== [PR72-D Stage 1: Dump SimplerEnv Frames] on $(hostname) $(date) ==="
$SIMP_PY -u experiments/revival_r72d_simpler_v2.py --stage dump_frames

echo "=== [PR72-D Stage 2: Single-Pass Parse, Raw 5v, Verifier v2 (tau=0.50), FEC Gates] $(date) ==="
$QWEN35_PY -u experiments/revival_r72d_simpler_v2.py --stage gates --models qwen35_9b,fastrua_9b

echo "=== [PR72-D Stage 3: Pre-Fault Clipped SimplerEnv Rollouts] $(date) ==="
$SIMP_PY -u experiments/revival_r72d_simpler_v2.py --stage rollouts --models qwen35_9b,fastrua_9b
echo "=== [PR72-D COMPLETE] $(date) ==="
