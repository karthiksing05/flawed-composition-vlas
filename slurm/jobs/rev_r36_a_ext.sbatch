#!/bin/bash
#SBATCH --job-name=rev_pr36_aext
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr36_aext_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr36_aext_%j.err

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
STAGE=${STAGE:?Must pass STAGE}
echo "=== PR36-A External REL_680 stage=$STAGE start $(date) on $(hostname) ==="
if [ "$STAGE" = "eval_ext_qwen35" ]; then
  $QWEN35_PY -u experiments/revival_r36_a_causal_coupling.py --stage eval_ext_qwen35
else
  $OVLA_PY -u experiments/revival_r36_a_causal_coupling.py --stage eval_ext_vla
fi
echo "=== PR36-A EXT stage=$STAGE COMPLETE $(date) ==="
