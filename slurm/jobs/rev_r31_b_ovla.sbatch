#!/bin/bash
#SBATCH --job-name=rev_pr31_b_ovla
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr31_b_ovla_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr31_b_ovla_%j.err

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
SEED=${SEED:?Must set SEED (7, 17, or 27)}

echo "=== PR31-B OpenVLA-7B Internal Refusal (SEED=$SEED) start $(date) on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) ==="
$OVLA_PY -u experiments/revival_r31_b_openvla7b_and_latency.py --stage train_openvla --seed "$SEED" --max-epochs 10

if [ "$SEED" = "7" ]; then
  echo "=== PR31-B OpenVLA-7B Synchronized Latency Benchmark ==="
  $OVLA_PY -u experiments/revival_r31_b_openvla7b_and_latency.py --stage latency_openvla
fi

echo "=== PR31-B OpenVLA-7B (SEED=$SEED) COMPLETE $(date) ==="
