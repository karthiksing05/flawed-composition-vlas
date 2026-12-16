#!/bin/bash
#SBATCH --job-name=rev_pr39_bjnt
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr39_bjnt_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr39_bjnt_%j.err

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
SEED=${SEED:?Must pass SEED}
VPORT=$((13500 + (SLURM_JOB_ID % 300)))
RPORT=$((13900 + (SLURM_JOB_ID % 300)))
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

wait_port() {
  for i in $(seq 1 150); do
    if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$1)); s.close()" 2>/dev/null; then return 0; fi
    sleep 2
  done
  exit 1
}

echo "=== PR39-B Joint 12-Skill Upper Bound seed=$SEED start $(date) on $(hostname) ==="
$SMOL_PY -u experiments/revival_r39_b_sanity_and_joint_upper.py --stage train_joint --seed "$SEED"

$SMOL_PY -u experiments/revival_r39_b_sanity_and_joint_upper.py --stage serve_router --port "$RPORT" &
PIDS+=("$!")
wait_port "$RPORT"

CKPT=$REPO/results/revival/r39_b_sanity_and_joint_upper/ckpts_s${SEED}/joint_12task_r96_rs_taskid.pt
$SMOL_PY -u experiments/revival_r39_b_sanity_and_joint_upper.py --stage serve_ckpt --ckpt "$CKPT" --port "$VPORT" &
PIDS+=("$!")
wait_port "$VPORT"

$LIBERO_PY -u experiments/revival_r39_b_sanity_and_joint_upper.py --stage eval_joint --port "$VPORT" --router-port "$RPORT" --seed "$SEED"
echo "=== PR39-B Joint Upper Bound seed=$SEED COMPLETE $(date) ==="
