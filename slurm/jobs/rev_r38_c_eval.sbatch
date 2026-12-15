#!/bin/bash
#SBATCH --job-name=rev_pr38_c
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr38_c_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr38_c_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
OVLA_PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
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
ARM=${ARM:?Must pass ARM}
BPORT=$((22600 + (SLURM_JOB_ID % 100)))
VPORT=$((22800 + (SLURM_JOB_ID % 100)))
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

wait_port() {
  python3 -c "
import socket, time
for _ in range(180):
    try:
        s = socket.create_connection(('127.0.0.1', $1), timeout=2); s.close(); break
    except OSError:
        time.sleep(2)
else:
    raise RuntimeError('Port $1 timeout')
"
}

echo "=== PR38-C Non-Priv Hybrid L4 arm=$ARM start $(date) on $(hostname) ==="
B_ARG=""
V_ARG=""
if [[ "$ARM" != "l1_openvla_oft" ]]; then
  $QWEN35_PY -u experiments/revival_r38_c_nonpriv_hybrid_l4.py --stage serve_brain --port "$BPORT" &
  PIDS+=("$!")
  wait_port "$BPORT"
  B_ARG="--brain-port $BPORT"
fi
if [[ "$ARM" == "l1_openvla_oft" || "$ARM" == "l3_unblocked_oft" || "$ARM" == "l4_hybrid_rgbonly" ]]; then
  $OVLA_PY -u experiments/revival_r35_a_unconfounded_cognition_and_oft.py --stage serve_oft_bidir --port "$VPORT" &
  PIDS+=("$!")
  wait_port "$VPORT"
  V_ARG="--vla-port $VPORT"
fi

$LIBERO_PY -u experiments/revival_r38_c_nonpriv_hybrid_l4.py --stage eval_arm --arm "$ARM" $B_ARG $V_ARG
echo "=== PR38-C arm=$ARM COMPLETE $(date) ==="
