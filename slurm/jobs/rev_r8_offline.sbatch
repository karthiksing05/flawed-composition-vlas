#!/bin/bash
#SBATCH --job-name=rev_r8_offline
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=bishop
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/rev_r8_offline_%j.log

set -euo pipefail
cd /nethome/ksingara3/flash/flawed-composition-vlas

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
PI05_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python

echo "=== R8 STAGE 1: SMOLVLA ==="
$SMOL_PY experiments/revival_r8_offline.py --stage smolvla
echo "=== R8 STAGE 2: XVLA ==="
$SMOL_PY experiments/revival_r8_offline.py --stage xvla
echo "=== R8 STAGE 3: PI05 ==="
$PI05_PY experiments/revival_r8_offline.py --stage pi05
echo "=== R8 STAGE 4: VERIFIERS ==="
$SMOL_PY experiments/revival_r8_offline.py --stage verifiers
echo "=== R8 STAGE 5: MERGE ==="
$SMOL_PY experiments/revival_r8_offline.py --stage merge
echo "=== ALL R8 OFFLINE STAGES COMPLETE ==="
