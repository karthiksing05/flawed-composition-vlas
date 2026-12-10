#!/bin/bash
#SBATCH --job-name=rev_r15_hp
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/rev_r15_hp_%j.log

set -euo pipefail
cd /nethome/ksingara3/flash/flawed-composition-vlas

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python

echo "=== PR15 STAGE 1: PARALLEL RENDER 297 512px RESET FRAMES (4 WORKERS) ==="
$LIBERO_PY experiments/revival_r15_highpower_neurosymbolic.py --stage render --workers 4
echo "=== PR15 STAGE 2: 6-ARM DE-CONFOUNDED + LOCALIZE-VERIFY + K1..K5 LORA AUDIT ==="
$SMOL_PY experiments/revival_r15_highpower_neurosymbolic.py --stage eval
echo "=== PR15 COMPLETE ==="
