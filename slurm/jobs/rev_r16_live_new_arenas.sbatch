#!/bin/bash
#SBATCH --job-name=rev_r16_live
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/rev_r16_live_%j.log

set -euo pipefail
cd /nethome/ksingara3/flash/flawed-composition-vlas

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH=/nethome/ksingara3/flash/flawed-composition-vlas:/coc/flash10/ksingara3/robot/openpi/src:/coc/flash10/ksingara3/robot/openpi/third_party/libero

PI05_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
VLA_PORT=8416
VLA_PID=""

cleanup() {
  if [ -n "${VLA_PID}" ]; then
    kill "${VLA_PID}" 2>/dev/null || true
    wait "${VLA_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

wait_for_port() {
  local port=$1
  for i in $(seq 1 120); do
    if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$port)); s.close()" 2>/dev/null; then
      echo "pi0.5 ready on port ${port} after ${i}x2s"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: pi0.5 failed to bind port ${port}"
  exit 1
}

echo "=== PR16: START FROZEN PI0.5 SERVER ==="
$PI05_PY experiments/revival_r16_live_new_arenas.py --stage serve_vla --vla-port $VLA_PORT --seed 7 &
VLA_PID=$!
wait_for_port $VLA_PORT

echo "=== PR16: RUN 40 LIVE EPISODES ON LIBERO-OBJECT + LIBERO-SPATIAL ==="
$LIBERO_PY experiments/revival_r16_live_new_arenas.py --stage rollout --vla-port $VLA_PORT
echo "=== PR16 COMPLETE ==="
