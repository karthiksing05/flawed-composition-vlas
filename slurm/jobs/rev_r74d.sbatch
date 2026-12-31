#!/bin/bash
#SBATCH --job-name=rev_r74d_simp10
#SBATCH --partition=overcap,tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r74d_simp10_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r74d_simp10_%j.err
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

echo "=== [PR74-D Stage 0: Ensure Single-VLM Convex Verifier Exported] on $(hostname) $(date) ==="
$QWEN35_PY -u experiments/revival_r74a_fresh_singlevlm_5rua.py --stage fit_convex

echo "=== [PR74-D Stage 1: Dump Brand-New SimplerEnv [10..19] Frames] $(date) ==="
$SIMP_PY -u experiments/revival_r74d_simpler_fresh10.py --stage dump_frames

echo "=== [PR74-D Stage 2: Zero-Overlap Parse, Raw 5v, Single-VLM Convex Verifier (tau=0.50), FEC Gates] $(date) ==="
$QWEN35_PY -u experiments/revival_r74d_simpler_fresh10.py --stage gates --models qwen35_9b,fastrua_9b

echo "=== [PR74-D Stage 3: Pre-Fault Clipped SimplerEnv Rollouts (All 8 Arms incl. Raw+Sweep & No-LLM)] $(date) ==="
$SIMP_PY -u experiments/revival_r74d_simpler_fresh10.py --stage rollouts --models qwen35_9b,fastrua_9b
echo "=== [PR74-D COMPLETE] $(date) ==="
