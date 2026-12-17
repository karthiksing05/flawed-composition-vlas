#!/bin/bash
#SBATCH --job-name=rev_pr43_ea1
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --nodelist=dynamics
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --array=0-11%8
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr43_ea1_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr43_ea1_%A_%a.err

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
ARMS=(l4_skills_r8 joint_12_1x_r96 replay_3x_r96 joint_12_3x_r96)
SEEDS=(77 88 99)
IDX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
ARM=${ARMS[$((IDX / 3))]}
SEED=${SEEDS[$((IDX % 3))]}

VPORT=$((16100 + IDX * 11))
RPORT=$((16500 + IDX * 11))
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

wait_port() {
  for i in $(seq 1 150); do
    if (echo >/dev/tcp/127.0.0.1/$1) 2>/dev/null; then return 0; fi
    sleep 2
  done
  echo "ERROR: port $1 timeout" >&2
  return 1
}

echo "=== PR43-A Eval (Cohort 1 pinned) arm=$ARM seed=$SEED on $(hostname) V=$VPORT R=$RPORT ==="
$SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm "$ARM" --seed "$SEED" --port "$VPORT" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r38_b_12skill_continual.py --stage serve_router --port "$RPORT" &
PIDS+=($!)
wait_port "$VPORT"
wait_port "$RPORT"

$LIBERO_PY -u experiments/revival_r43_a_6seed_pinned.py --stage eval --arm "$ARM" --seed "$SEED" --vla-port "$VPORT" --router-port "$RPORT"
echo "=== PR43-A Eval arm=$ARM seed=$SEED COMPLETE $(date) ==="
