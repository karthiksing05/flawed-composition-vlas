#!/bin/bash
#SBATCH --job-name=rev_r6_offline
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/rev_r6_offline_%j.log

set -euo pipefail
cd /nethome/ksingara3/flash/flawed-composition-vlas

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src

SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
PI05_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python

echo "=== STAGE 1: SMOLVLA ==="
if [ ! -f results/revival/r6_part_smolvla.json ]; then
  $SMOL_PY experiments/revival_r6_view1_and_frontier.py --stage smolvla
fi
echo "=== STAGE 2: XVLA ==="
if [ ! -f results/revival/r6_part_xvla.json ]; then
  $SMOL_PY experiments/revival_r6_view1_and_frontier.py --stage xvla
fi
echo "=== STAGE 3: PI05 ==="
if [ ! -f results/revival/r6_part_pi05.json ]; then
  $PI05_PY experiments/revival_r6_view1_and_frontier.py --stage pi05
fi
echo "=== STAGE 4: VERIFIERS ==="
if [ ! -f results/revival/r6_part_verifiers.json ]; then
  $SMOL_PY experiments/revival_r6_view1_and_frontier.py --stage verifiers
fi
echo "=== STAGE 5: MERGE ==="
$SMOL_PY experiments/revival_r6_view1_and_frontier.py --stage merge
echo "=== ALL R6 OFFLINE STAGES COMPLETE ==="
