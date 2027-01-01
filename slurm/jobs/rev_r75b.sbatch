#!/bin/bash
#SBATCH --job-name=rev_r75b_simp20
#SBATCH --partition=overcap,tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r75b_simp20_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r75b_simp20_%j.err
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

echo "=== [PR75-B Stage 0: Ensure Single-VLM Convex Verifier Exported] on $(hostname) $(date) ==="
$QWEN35_PY -u experiments/revival_r75a_hd512_5rua_fresh67.py --stage fit_convex

echo "=== [PR75-B Stage 1: Dump Brand-New SimplerEnv [20..29] Frames] $(date) ==="
$SIMP_PY -u experiments/revival_r75b_simpler_fresh20.py --stage dump_frames

echo "=== [PR75-B Stage 2: Zero-Overlap Parse, Raw 5v, Single-VLM Convex Verifier (tau=0.50), FEC Gates] $(date) ==="
$QWEN35_PY -u experiments/revival_r75b_simpler_fresh20.py --stage gates --models qwen35_9b,fastrua_9b

echo "=== [PR75-B Stage 3: Pre-Fault Clipped SimplerEnv Rollouts (All 8 Arms incl. Bug-Fixed No-LLM)] $(date) ==="
$SIMP_PY -u experiments/revival_r75b_simpler_fresh20.py --stage rollouts --models qwen35_9b,fastrua_9b
$QWEN35_PY -u experiments/revival_r75_full_stats.py
echo "=== [PR75-B COMPLETE] $(date) ==="
