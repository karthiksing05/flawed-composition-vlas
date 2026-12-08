#!/bin/bash
#SBATCH --job-name=rev_r8_abstain
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/rev_r8_abstain_%j.log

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
PORT=8265

if [ ! -f results/revival/r8_abstain_bc/smolvla_abstain_bc.pt ]; then
  echo "=== R8 ABSTAIN-BC STAGE 1: TRAIN (400 STEPS, JOINT VLM+EXPERT LORA) ==="
  $SMOL_PY experiments/revival_r8_abstain_bc.py --stage train --steps 400 --rank 16 --lr 2e-4 --batch 16 --seed 7
else
  echo "=== R8 ABSTAIN-BC STAGE 1: REUSING ALREADY-TRAINED ADAPTER FROM LOCKED RUN ==="
fi

echo "=== R8 ABSTAIN-BC STAGE 2: SERVE + LIVE EVAL (76 EPISODES) ==="
$SMOL_PY experiments/revival_r8_abstain_bc.py --stage serve --port $PORT --seed 7 > logs/rev_r8_srv_abstain_${SLURM_JOB_ID}.log 2>&1 &
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true" EXIT

for i in $(seq 1 90); do
  if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then
    echo "SmolVLA-AbstainBC server ready after ${i}x2s"
    break
  fi
  sleep 2
done

$LIBERO_PY experiments/revival_r8_abstain_bc.py --stage client --port $PORT --max-steps 400 --replan 5 --seed 7
echo "=== R8 ABSTAIN-BC COMPLETE ==="
