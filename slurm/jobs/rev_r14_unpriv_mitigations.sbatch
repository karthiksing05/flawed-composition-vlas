#!/bin/bash
#SBATCH --job-name=rev_r14_mitig
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rev_r14_mitig_%j.log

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

echo "=== PR14 STAGE 1: RENDER EXACT 120 PR13 512px RESET FRAMES ==="
$LIBERO_PY experiments/revival_r14_unprivileged_mitigations.py --stage render
echo "=== PR14 STAGE 2: UNPRIVILEGED PARSING, ROBOABSTENTION DEFENSIVE-ICL, & OWLV2 LOCALIZED AUDIT ==="
$SMOL_PY experiments/revival_r14_unprivileged_mitigations.py --stage eval
echo "=== PR14 COMPLETE ==="
