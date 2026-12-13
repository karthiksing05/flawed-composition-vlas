#!/bin/bash
#SBATCH --job-name=rev_pr32_b_rua
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr32_b_rua_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr32_b_rua_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments

cd "$REPO"
echo "=== PR32-B Matched/Sub-7B RUA Cognitive Preservation Audit start $(date) on $(hostname) ==="
for MK in fast_rua_4b fast_rua_9b neso_4b qwen25_7b; do
  $QWEN35_PY -u experiments/revival_r32_b_cognitive_erosion_and_oft.py --stage rua_cognitive --model-key "$MK"
done
echo "=== PR32-B RUA Cognitive Preservation COMPLETE $(date) ==="
