#!/bin/bash
#SBATCH --job-name=rev_r9_e2b
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/rev_r9_e2b_%j.log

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
PORT=8274

echo "=== PR9b E2b: STARTING MODULAR PERCEPTION SERVER (Qwen2.5-VL-7B JSON + GDINO-512) ==="
$SMOL_PY experiments/revival_r9_e2b_modular_fixed.py --stage serve_perception --port $PORT --tau-det 0.25 > logs/rev_r9_e2b_srv_${SLURM_JOB_ID}.log 2>&1 &
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true" EXIT

for i in $(seq 1 120); do
  if ! kill -0 $SRV_PID 2>/dev/null; then
    echo "ERROR: E2b perception server died early!"
    cat logs/rev_r9_e2b_srv_${SLURM_JOB_ID}.log
    exit 1
  fi
  if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then
    echo "E2b perception server ready after ${i}x2s"
    break
  fi
  sleep 2
done

echo "=== PR9b E2b: RUNNING FIXED MODULAR RGB-D & ORACLE-3D LIVE CLIENT (352 EPISODES) ==="
$LIBERO_PY experiments/revival_r9_e2b_modular_fixed.py --stage client --port $PORT
echo "=== PR9b E2b COMPLETE ==="
