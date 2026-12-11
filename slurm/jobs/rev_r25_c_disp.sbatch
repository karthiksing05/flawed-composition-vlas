#!/bin/bash
#SBATCH --job-name=pr25c_disp
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr25_c_disp_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr25_c_disp_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
cd "$REPO"

export PYTHONUNBUFFERED=1
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.28
export PYTHONPATH=$REPO:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

PI05_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python

VLA_PORT=$((8610 + (SLURM_JOB_ID % 100)))
VLA_PID=""
cleanup() { [ -n "$VLA_PID" ] && kill "$VLA_PID" 2>/dev/null || true; }
trap cleanup EXIT

$PI05_PY experiments/revival_r25_c_live_unmirrored.py --stage serve_vla --vla-port $VLA_PORT --seed 7 &
VLA_PID=$!
for i in $(seq 1 150); do
  if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$VLA_PORT)); s.close()" 2>/dev/null; then break; fi
  sleep 2
done
$LIBERO_PY experiments/revival_r25_c_live_unmirrored.py --stage raw_disp_control --vla-port $VLA_PORT --max-steps 400 --replan 5
