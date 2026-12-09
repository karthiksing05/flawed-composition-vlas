#!/bin/bash
#SBATCH --job-name=rev_r9_e3
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/rev_r9_e3_%j.log

set -euo pipefail
cd /nethome/ksingara3/flash/flawed-composition-vlas

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python

echo "=== PR9 E3 STAGE 1: RENDER 27 MULTI-ROOM SCENES + RGB-D + BLANK/SHUFFLE ==="
$LIBERO_PY experiments/revival_r9_e3_multiroom_eval.py --stage render

echo "=== PR9 E3 STAGE 2: EVALUATE ALL ARMS + LORO + BIR-CONSTRAINED + CLUSTERED BOOTSTRAP ==="
$SMOL_PY experiments/revival_r9_e3_multiroom_eval.py --stage eval
echo "=== PR9 E3 COMPLETE ==="
