#!/bin/bash
#SBATCH --job-name=rev_pr32_b_vla
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr32_b_vla_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr32_b_vla_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
OVLA_PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments

cd "$REPO"
echo "=== PR32-B 3-Stage Zero-Shot + Frozen-MLP + OpenVLA-OFT Latency start $(date) on $(hostname) ==="
$OVLA_PY -u experiments/revival_r32_b_cognitive_erosion_and_oft.py --stage zeroshot_vla
for ST in stage0_prismatic stage1_openvla_oxe stage2_openvla_libero; do
  $OVLA_PY -u experiments/revival_r32_b_cognitive_erosion_and_oft.py --stage frozen_vla --model-stage "$ST"
done
$OVLA_PY -u experiments/revival_r32_b_cognitive_erosion_and_oft.py --stage latency_oft
echo "=== PR32-B VLA Core COMPLETE $(date) ==="
