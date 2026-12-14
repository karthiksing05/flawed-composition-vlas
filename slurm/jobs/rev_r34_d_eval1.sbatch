#!/bin/bash
#SBATCH --job-name=rev_pr34_de
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a5000:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_de_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr34_de_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBERO_PY=$ROBOT/examples/libero/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENPI_DATA_HOME=/coc/flash10/ksingara3/robot/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
SEED=${SEED:?Must pass SEED (11, 22, or 33)}
ARM=${ARM:?Must pass ARM (olora_r64_rs_taskid or olora_replay_r64_rs_taskid)}
echo "=== PR34-D Eval-Only arm=$ARM seed=$SEED start $(date) on $(hostname) ==="

RPORT=$((20100 + (SLURM_JOB_ID % 180)))
VPORT=$((RPORT + 200))
$SMOL_PY -u experiments/revival_r32_a_routed_scaled_continual.py --stage serve_router --router-port "$RPORT" &
RPID=$!
$SMOL_PY -u experiments/revival_r34_d_olora_continual.py --stage serve_vla --arm "$ARM" --seed "$SEED" --vla-port "$VPORT" &
VPID=$!
trap 'kill $RPID $VPID 2>/dev/null || true' EXIT

for P in $RPORT $VPORT; do
  for i in $(seq 1 90); do
    if python3 -c "import socket; s=socket.create_connection(('127.0.0.1', $P), 1); s.close()" 2>/dev/null; then
      echo "Port $P ready (${i}s)"
      break
    fi
    sleep 2
  done
done

$LIBERO_PY -u experiments/revival_r34_d_olora_continual.py --stage client --arm "$ARM" --seed "$SEED" --vla-port "$VPORT" --router-port "$RPORT"
kill $VPID $RPID 2>/dev/null || true
wait $VPID $RPID 2>/dev/null || true
echo "=== PR34-D Eval-Only arm=$ARM seed=$SEED COMPLETE $(date) ==="
