#!/bin/bash
#SBATCH --job-name=rev_pr37_ablk
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr37_ablk_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr37_ablk_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
OVLA_PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments:/coc/flash10/ksingara3/robot/openpi/src

cd "$REPO"
WHICH=${WHICH:?Must pass WHICH (qwen35|vla)}
echo "=== PR37-A Blank-Image LM Control which=$WHICH start $(date) on $(hostname) ==="
if [ "$WHICH" = "qwen35" ]; then
  $QWEN35_PY -u experiments/revival_r37_a_real_causal_coupling.py --stage blank_lm --which qwen35
else
  $OVLA_PY -u experiments/revival_r37_a_real_causal_coupling.py --stage blank_lm --which vla
fi
echo "=== PR37-A BLANK which=$WHICH COMPLETE $(date) ==="
