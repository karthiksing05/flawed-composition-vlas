#!/bin/bash
#SBATCH --job-name=rev_r9_diag
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/rev_r9_diag_%j.log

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
PORT=8266

echo "=== R9 DIAG STAGE 1: OPEN-LOOP ACTION NORMS + SMOLVLA CAL_V3 PER-ITEM ==="
$SMOL_PY experiments/revival_r9_abstain_diag.py --stage offline_diag

echo "=== R9 DIAG STAGE 2: MATCHED 400-STEP FROZEN RAW SMOLVLA LIVE (40 EPISODES) ==="
$SMOL_PY experiments/revival_r9_abstain_diag.py --stage serve_raw --port $PORT --seed 7 > logs/rev_r9_srv_raw_${SLURM_JOB_ID}.log 2>&1 &
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true" EXIT

for i in $(seq 1 90); do
  if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then
    echo "Raw SmolVLA server ready after ${i}x2s"
    break
  fi
  sleep 2
done

$LIBERO_PY experiments/revival_r9_abstain_diag.py --stage client_raw --port $PORT --max-steps 400 --replan 5 --seed 7
echo "=== R9 DIAG COMPLETE ==="
