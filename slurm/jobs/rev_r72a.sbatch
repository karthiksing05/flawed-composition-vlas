#!/bin/bash
#SBATCH --job-name=rev_r72a_gv2
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:2080_ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r72a_gv2_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r72a_gv2_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /nethome/ksingara3/flash/flawed-composition-vlas

echo "=== [PR72-A: Grounded-VLM Convex Nested-CV Verifier v2] on $(hostname) $(date) ==="
/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python -u experiments/revival_r72a_grounded_verifier.py
echo "=== [PR72-A COMPLETE] $(date) ==="
