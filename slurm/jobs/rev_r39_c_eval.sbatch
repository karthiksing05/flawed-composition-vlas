#!/bin/bash
#SBATCH --job-name=rev_pr39_c
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr39_c_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr39_c_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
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
SEED=${SEED:?Must pass SEED}
VPORT=$((14500 + (SLURM_JOB_ID % 300)))
BPORT=$((14900 + (SLURM_JOB_ID % 300)))
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

wait_port() {
  for i in $(seq 1 150); do
    if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$1)); s.close()" 2>/dev/null; then return 0; fi
    sleep 2
  done
  echo "ERROR: port $1 timeout"
  exit 1
}

if [[ "$ARM" == "l1_mono_seq" ]]; then
  PR38B_ARM="mono_r96_rs_taskid"
elif [[ "$ARM" == "l4_unified_hybrid" ]]; then
  PR38B_ARM="detached_iso_r8_routed"
else
  PR38B_ARM="replay_3x_r96_rs_taskid"
fi

echo "=== PR39-C Unified Hybrid L4 arm=$ARM (ckpt=$PR38B_ARM) seed=$SEED start $(date) on $(hostname) ==="
B_ARG="--brain-port 0"
if [[ "$ARM" != "l1_mono_seq" ]]; then
  $QWEN35_PY -u experiments/revival_r39_c_unified_hybrid_l4.py --stage serve_brain --brain-port "$BPORT" &
  PIDS+=("$!")
  wait_port "$BPORT"
  B_ARG="--brain-port $BPORT"
fi

$SMOL_PY -u experiments/revival_r38_b_12skill_continual.py --stage serve_vla --arm "$PR38B_ARM" --seed "$SEED" --port "$VPORT" &
PIDS+=("$!")
wait_port "$VPORT"

$LIBERO_PY -u experiments/revival_r39_c_unified_hybrid_l4.py --stage eval --arm "$ARM" --seed "$SEED" --vla-port "$VPORT" $B_ARG
echo "=== PR39-C COMPLETE arm=$ARM seed=$SEED $(date) ==="
