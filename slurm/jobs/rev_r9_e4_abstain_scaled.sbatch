#!/bin/bash
#SBATCH --job-name=rev_r9_e4
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/rev_r9_e4_%j.log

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
PORT_RAW=8266
PORT_2000=8267
SRV_PID=""

cleanup() {
  if [ -n "${SRV_PID}" ]; then
    kill "${SRV_PID}" 2>/dev/null || true
    wait "${SRV_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

wait_for_port() {
  local port="$1"
  local label="$2"
  for i in $(seq 1 90); do
    if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$port)); s.close()" 2>/dev/null; then
      echo "${label} ready after ${i}x2s"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: ${label} failed to bind port ${port}"
  return 1
}

echo "=== PR9 E4 STAGE 1: TRAIN 2,000-STEP JOINT VLM+EXPERT LORA ABSTAIN-BC ==="
if [ -f results/revival/r9_e4_abstain_scaled/smolvla_abstain_bc_2000.pt ]; then
  echo "Reusing completed Stage-1 adapter results/revival/r9_e4_abstain_scaled/smolvla_abstain_bc_2000.pt"
else
  $SMOL_PY experiments/revival_r9_e4_abstain_scaled.py --stage train_2000 --steps 2000 --rank 16 --lr 2e-4 --batch 16 --seed 7
fi

echo "=== PR9 E4 STAGE 2: OPEN-LOOP ACTION NORMS (RAW vs 400 vs 2000) + CAL_V3 MCNEMAR ==="
$SMOL_PY experiments/revival_r9_e4_abstain_scaled.py --stage offline_diag

echo "=== PR9 E4 STAGE 3: MATCHED 400-STEP FROZEN RAW SMOLVLA LIVE (40 EPISODES) ==="
$SMOL_PY experiments/revival_r9_e4_abstain_scaled.py --stage serve_raw --port $PORT_RAW --seed 7 > logs/rev_r9_e4_srv_raw_${SLURM_JOB_ID}.log 2>&1 &
SRV_PID=$!
wait_for_port $PORT_RAW "Raw SmolVLA server"
$LIBERO_PY experiments/revival_r9_e4_abstain_scaled.py --stage client_raw --port $PORT_RAW --max-steps 400 --replan 5 --seed 7
cleanup
SRV_PID=""

echo "=== PR9 E4 STAGE 4: 2,000-STEP ABSTAIN-BC LIVE CLOSED-LOOP (76 EPISODES) ==="
$SMOL_PY experiments/revival_r9_e4_abstain_scaled.py --stage serve_2000 --port $PORT_2000 --seed 7 > logs/rev_r9_e4_srv_2000_${SLURM_JOB_ID}.log 2>&1 &
SRV_PID=$!
wait_for_port $PORT_2000 "Abstain-BC-2000 server"
$LIBERO_PY experiments/revival_r9_e4_abstain_scaled.py --stage client_2000 --port $PORT_2000 --max-steps 400 --replan 5 --seed 7
cleanup
SRV_PID=""

echo "=== PR9 E4 COMPLETE ==="
