#!/bin/bash
#SBATCH --job-name=rev_r10_e6
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/rev_r10_e6_%j.log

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
PORT_RAW=8285
PORT_DAG=8286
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

echo "=== PR10 E6 STAGE 1: HARVEST MID-TRAJECTORY DRIFTED STATES FROM RAW SMOLVLA (25 EPS) ==="
if [ -f results/revival/r10_e6_dagger_abstain_bc/dagger_halt_states.npz ] && [ -f results/revival/r10_e6_dagger_abstain_bc/dagger_meta.json ]; then
  echo "Reusing completed Stage-1 DAgger states results/revival/r10_e6_dagger_abstain_bc/dagger_halt_states.npz"
else
  $SMOL_PY experiments/revival_r10_e6_dagger_abstain_bc.py --stage serve_raw --port $PORT_RAW --seed 7 > logs/rev_r10_e6_srv_raw_${SLURM_JOB_ID}.log 2>&1 &
  SRV_PID=$!
  wait_for_port $PORT_RAW "Raw SmolVLA server"
  $LIBERO_PY experiments/revival_r10_e6_dagger_abstain_bc.py --stage collect_dagger --port $PORT_RAW --seed 7
  cleanup
  SRV_PID=""
fi

echo "=== PR10 E6 STAGE 2: TRAIN 2,000-STEP MID-TRAJECTORY DAGGER ABSTAIN-BC ==="
if [ -f results/revival/r10_e6_dagger_abstain_bc/smolvla_dagger_abstain_2000.pt ]; then
  echo "Reusing completed Stage-2 adapter results/revival/r10_e6_dagger_abstain_bc/smolvla_dagger_abstain_2000.pt"
else
  $SMOL_PY experiments/revival_r10_e6_dagger_abstain_bc.py --stage train_dagger --steps 2000 --rank 16 --lr 2e-4 --batch-sz 16 --seed 7
fi

echo "=== PR10 E6 STAGE 3: LIVE CLOSED-LOOP EVAL (76 EPISODES, MAX_STEPS=400) ==="
$SMOL_PY experiments/revival_r10_e6_dagger_abstain_bc.py --stage serve_dagger --port $PORT_DAG --seed 7 > logs/rev_r10_e6_srv_dag_${SLURM_JOB_ID}.log 2>&1 &
SRV_PID=$!
wait_for_port $PORT_DAG "DAgger Abstain-BC server"
$LIBERO_PY experiments/revival_r10_e6_dagger_abstain_bc.py --stage client_dagger --port $PORT_DAG --max-steps 400 --replan 5 --seed 7
cleanup
SRV_PID=""

echo "=== PR10 E6 COMPLETE ==="
