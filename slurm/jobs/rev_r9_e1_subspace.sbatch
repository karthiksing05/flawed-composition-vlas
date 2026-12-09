#!/bin/bash
#SBATCH --job-name=rev_r9_e1
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rev_r9_e1_%j.log

set -euo pipefail
cd /nethome/ksingara3/flash/flawed-composition-vlas

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
PI05_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
GROOT_PY=/coc/flash10/ksingara3/robot/groot/.venv/bin/python

echo "=== PR9 E1 STAGE 1: LIBERO-GOAL BDDL & PARTNER-MATCHED AUDIT ==="
$LIBERO_PY experiments/revival_r9_e1_subspace_and_audit.py --stage audit

echo "=== PR9 E1 STAGE 2: PI05 2x2 SUBSPACE ==="
$PI05_PY experiments/revival_r9_e1_subspace_and_audit.py --stage pi05

echo "=== PR9 E1 STAGE 3: SMOLVLA 2x2 SUBSPACE ==="
$SMOL_PY experiments/revival_r9_e1_subspace_and_audit.py --stage smolvla

echo "=== PR9 E1 STAGE 4: XVLA 2x2 SUBSPACE ==="
$SMOL_PY experiments/revival_r9_e1_subspace_and_audit.py --stage xvla

echo "=== PR9 E1 STAGE 5: GROOT 2x2 SUBSPACE ==="
$GROOT_PY experiments/revival_r9_e1_subspace_and_audit.py --stage groot

echo "=== PR9 E1 STAGE 6: MERGE ==="
$SMOL_PY experiments/revival_r9_e1_subspace_and_audit.py --stage merge
echo "=== PR9 E1 COMPLETE ==="
