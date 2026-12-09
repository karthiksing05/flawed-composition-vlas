#!/bin/bash
#SBATCH --job-name=rev_r10_e5b_pi
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/rev_r10_e5b_pi05_%j.log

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
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
PORT=8282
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
    if $PI05_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then
      echo "pi0.5 server ready after ${i}x2s"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: pi0.5 server failed to bind port $PORT"
  return 1
}

echo "=== PR10 E5b: INTEGRATED CLASS-3B LIVE DEPLOYMENT (PI0.5, 212 EPISODES) ==="
$PI05_PY experiments/revival_r10_e5b_integrated_live.py --stage serve --model pi05 --port $PORT --seed 7 > logs/rev_r10_e5b_srv_pi05_${SLURM_JOB_ID}.log 2>&1 &
SRV_PID=$!
wait_for_port
$LIBERO_PY experiments/revival_r10_e5b_integrated_live.py --stage client --model pi05 --port $PORT --max-steps 400 --replan 5 --seed 7
echo "=== PR10 E5b PI0.5 COMPLETE ==="
