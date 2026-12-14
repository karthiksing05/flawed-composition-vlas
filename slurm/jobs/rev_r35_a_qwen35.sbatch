#!/bin/bash
#SBATCH --job-name=rev_pr35_aqw
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr35_aqw_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr35_aqw_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
echo "=== PR35-A Qwen3.5 Base & RUA Multi-Layer start $(date) on $(hostname) ==="

$QWEN35_PY -u experiments/revival_r35_a_unconfounded_cognition_and_oft.py --stage prefetch_bases
$QWEN35_PY -u experiments/revival_r35_a_unconfounded_cognition_and_oft.py --stage build_vcs340

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

for MK in base_qwen35_4b fast_rua_4b neso_4b base_qwen35_9b fast_rua_9b; do
  $QWEN35_PY -u experiments/revival_r35_a_unconfounded_cognition_and_oft.py --stage eval_qwen35 --model-key "$MK"
done

echo "=== PR35-A QWEN35 COMPLETE $(date) ==="
