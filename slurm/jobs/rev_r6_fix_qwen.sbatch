#!/bin/bash
#SBATCH --job-name=rev_r6_fix_qwen
#SBATCH --partition=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=bishop
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rev_r6_fix_qwen_%j.log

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
PI05_PY=/coc/flash10/ksingara3/robot/openpi/.venv/bin/python
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python

echo "=== 1/4: VERIFIERS (A<->B INDEX FIX) ==="
rm -f results/revival/r6_part_verifiers.json
$SMOL_PY experiments/revival_r6_view1_and_frontier.py --stage verifiers

echo "=== 2/4: MERGE ==="
$SMOL_PY experiments/revival_r6_view1_and_frontier.py --stage merge

echo "=== 3/4: LIVE SMOLVLA qwen_joint_512 ==="
PORT1=8231
$SMOL_PY experiments/revival_r6_live_serve.py --role server --model smolvla --port $PORT1 --seed 7 > logs/rev_r6_srv_smol_fix_${SLURM_JOB_ID}.log 2>&1 &
SRV1=$!
trap "kill $SRV1 2>/dev/null || true" EXIT
for i in $(seq 1 90); do
  if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT1)); s.close()" 2>/dev/null; then
    echo "SmolVLA server ready after ${i}x2s"
    break
  fi
  sleep 2
done
$LIBERO_PY experiments/revival_r6_live_serve.py --role client --model smolvla --port $PORT1 --max-steps 400 --replan 5 --seed 7 --only-arm qwen_joint_512
kill $SRV1 2>/dev/null || true
wait $SRV1 2>/dev/null || true

echo "=== 4/4: LIVE PI05 qwen_joint_512 ==="
PORT2=8232
$PI05_PY experiments/revival_r6_live_serve.py --role server --model pi05 --port $PORT2 --seed 7 > logs/rev_r6_srv_pi05_fix_${SLURM_JOB_ID}.log 2>&1 &
SRV2=$!
trap "kill $SRV2 2>/dev/null || true" EXIT
for i in $(seq 1 90); do
  if $PI05_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT2)); s.close()" 2>/dev/null; then
    echo "pi0.5 server ready after ${i}x2s"
    break
  fi
  sleep 2
done
$LIBERO_PY experiments/revival_r6_live_serve.py --role client --model pi05 --port $PORT2 --max-steps 400 --replan 5 --seed 7 --only-arm qwen_joint_512
kill $SRV2 2>/dev/null || true
wait $SRV2 2>/dev/null || true
echo "=== ALL QWEN FIX STAGES COMPLETE ==="
