#!/bin/bash
#SBATCH --job-name=rev_r71d_cot
#SBATCH --partition=overcap
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r71d_cot_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r71d_cot_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /nethome/ksingara3/flash/flawed-composition-vlas

echo "=== [PR71-D: Qwen3.5-4B & 9B Full-Budget JSON-CoT Audit] on $(hostname) $(date) ==="
/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python -u experiments/revival_r71d_sym_cot_audit.py --tiers qwen35_4b,qwen35_9b
echo "=== [PR71-D: Qwen2.5-VL-7B Full-Budget JSON-CoT Audit] $(date) ==="
/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python -u experiments/revival_r71d_sym_cot_audit.py --tiers qwen25_7b
echo "=== [PR71-D COMPLETE] $(date) ==="
