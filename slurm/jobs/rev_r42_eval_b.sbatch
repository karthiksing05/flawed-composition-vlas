#!/bin/bash
#SBATCH --job-name=rev_pr42_eb
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-23%8
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr42_eb_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr42_eb_%A_%a.err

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
ARMS=(l4_skills_notool l4_skills_tool l3b_joint1x_notool l3b_joint1x_tool l3b_joint3x_notool l3b_joint3x_tool l3b_joint3x_noprefix_notool l3b_replay3x_tool)
CKPTS=(l4_skills_r8 l4_skills_r8 joint_12_1x_r96 joint_12_1x_r96 joint_12_3x_r96 joint_12_3x_r96 joint_12_3x_noprefix_r96 replay_3x_r96)
SEEDS=(44 55 66)
IDX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
AIDX=$((IDX / 3))
ARM=${ARMS[$AIDX]}
CKPT=${CKPTS[$AIDX]}
SEED=${SEEDS[$((IDX % 3))]}

VPORT=$((17100 + (IDX * 7) + (SLURM_JOB_ID % 5)))
BPORT=$((17500 + (IDX * 7) + (SLURM_JOB_ID % 5)))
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

echo "=== PR42-B 2x2 Unified arm=$ARM (ckpt=$CKPT) seed=$SEED (idx=$IDX) start $(date) on $(hostname) ==="
$SMOL_PY -u experiments/revival_r42_b_2x2_unified_newpairs.py --stage serve_brain --brain-port "$BPORT" &
PIDS+=("$!")
wait_port "$BPORT"

$SMOL_PY -u experiments/revival_r42_train_fresh_seeds.py --stage serve_ckpt --arm "$CKPT" --seed "$SEED" --port "$VPORT" &
PIDS+=("$!")
wait_port "$VPORT"

$LIBERO_PY -u experiments/revival_r42_b_2x2_unified_newpairs.py --stage eval --arm "$ARM" --seed "$SEED" --vla-port "$VPORT" --brain-port "$BPORT"
echo "=== PR42-B 2x2 Unified arm=$ARM seed=$SEED COMPLETE $(date) ==="
