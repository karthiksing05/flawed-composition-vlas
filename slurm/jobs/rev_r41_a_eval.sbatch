#!/bin/bash
#SBATCH --job-name=rev_pr41_aev
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr41_aev_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr41_aev_%j.err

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
ARM=${ARM:?Must pass ARM}
SEED=${SEED:?Must pass SEED}
VPORT=$((14100 + (SLURM_JOB_ID % 300)))
RPORT=$((14500 + (SLURM_JOB_ID % 300)))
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

echo "=== PR41-A Fresh Eval arm=$ARM seed=$SEED start $(date) on $(hostname) ==="
$SMOL_PY -u experiments/revival_r39_b_sanity_and_joint_upper.py --stage serve_router --port "$RPORT" &
PIDS+=("$!")
wait_port "$RPORT"

if [[ "$ARM" == "l4_skills_r8" ]]; then
  $SMOL_PY -u experiments/revival_r38_b_12skill_continual.py --stage serve_vla --arm detached_iso_r8_routed --seed "$SEED" --port "$VPORT" &
elif [[ "$ARM" == "replay_3x_r96" ]]; then
  $SMOL_PY -u experiments/revival_r38_b_12skill_continual.py --stage serve_vla --arm replay_3x_r96_rs_taskid --seed "$SEED" --port "$VPORT" &
else
  $SMOL_PY -u experiments/revival_r41_a_joint3x_fresh.py --stage serve_ckpt --arm "$ARM" --seed "$SEED" --port "$VPORT" &
fi
PIDS+=("$!")
wait_port "$VPORT"

$LIBERO_PY -u experiments/revival_r41_a_joint3x_fresh.py --stage eval_fresh --arm "$ARM" --seed "$SEED" --vla-port "$VPORT" --router-port "$RPORT"
echo "=== PR41-A Fresh Eval arm=$ARM seed=$SEED COMPLETE $(date) ==="
