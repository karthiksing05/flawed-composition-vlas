#!/bin/bash
#SBATCH --job-name=rev_r11_a_ldr
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --output=logs/rev_r11_a_ldr_%j.log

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
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
PORT=8296
SRV_PID=""

cleanup() {
  if [ -n "${SRV_PID}" ]; then
    kill "${SRV_PID}" 2>/dev/null || true
    wait "${SRV_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

wait_for_port() {
  for i in $(seq 1 120); do
    if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then
      echo "PR11-A server ready after ${i}x2s"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: PR11-A server failed to bind port $PORT"
  exit 1
}

echo "=== PR11-A: E6 MANUAL LOADER SANITY CHECK ON E4 ADAPTER ==="
$SMOL_PY experiments/revival_r11_e6_loader_check.py --stage serve --port $PORT --seed 7 &
SRV_PID=$!
wait_for_port
$LIBERO_PY experiments/revival_r11_e6_loader_check.py --stage client --port $PORT --max-steps 400 --replan 5 --seed 7
echo "=== PR11-A COMPLETE ==="
