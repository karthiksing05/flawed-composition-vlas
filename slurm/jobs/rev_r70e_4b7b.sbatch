#!/bin/bash
#SBATCH --job-name=rev_r70e_4b7b
#SBATCH --partition=overcap
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70e_4b7b_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70e_4b7b_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /nethome/ksingara3/flash/flawed-composition-vlas

echo "=== [PR70-E 4B] on $(hostname) $(date) ==="
/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python -u experiments/revival_r70e_unbiased_cv_and_sym_prompt.py --stage sym_latin --tiers qwen35_4b
echo "=== [PR70-E 7B] on $(hostname) $(date) ==="
/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python -u experiments/revival_r70e_unbiased_cv_and_sym_prompt.py --stage sym_latin --tiers qwen25_7b
echo "=== [PR70-E 4B/7B COMPLETE] $(date) ==="
