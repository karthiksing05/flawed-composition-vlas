#!/bin/bash
#SBATCH --job-name=rev_pr44_bbase
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --nodelist=dynamics
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --array=0-2
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr44_bbase_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr44_bbase_%A_%a.err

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
SEEDS=(77 88 99)
IDX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
SEED=${SEEDS[$IDX]}
PL4=$((17200 + IDX * 31))
PJ3=$((17205 + IDX * 31))
PJ1=$((17210 + IDX * 31))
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

echo "=== PR44-B Baselines seed=$SEED on $(hostname) ports=$PL4/$PJ3/$PJ1 ==="
$SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm l4_skills_r8 --seed "$SEED" --port "$PL4" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm joint_12_3x_r96 --seed "$SEED" --port "$PJ3" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r43_a_6seed_pinned.py --stage serve_ckpt --arm joint_12_1x_r96 --seed "$SEED" --port "$PJ1" &
PIDS+=($!)
wait_port "$PL4"
wait_port "$PJ3"
wait_port "$PJ1"

$LIBERO_PY -u experiments/revival_r44_b_action_grounded_detachment.py \
  --stage eval_baselines --seed "$SEED" --vla-l4-port "$PL4" --vla-j3-port "$PJ3" --vla-j1-port "$PJ1"
echo "=== PR44-B Baselines seed=$SEED COMPLETE $(date) ==="
