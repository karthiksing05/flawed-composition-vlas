#!/bin/bash
#SBATCH --job-name=rev_pr32_b_lora
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr32_b_lora_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr32_b_lora_%j.err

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
MODEL_STAGE=${MODEL_STAGE:-stage0_prismatic}
SEED=${SEED:?Must set SEED}
SAVE_FLAG=""
if [ "${SAVE_LORA:-0}" = "1" ]; then
  SAVE_FLAG="--save-lora"
fi
echo "=== PR32-B LoRA (${MODEL_STAGE} s${SEED} save=${SAVE_LORA:-0}) start $(date) on $(hostname) ==="
$OVLA_PY -u experiments/revival_r32_b_cognitive_erosion_and_oft.py \
  --stage lora_stage --model-stage "$MODEL_STAGE" --seed "$SEED" --max-epochs 10 $SAVE_FLAG
echo "=== PR32-B LoRA (${MODEL_STAGE} s${SEED}) COMPLETE $(date) ==="
