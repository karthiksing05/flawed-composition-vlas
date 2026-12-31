#!/bin/bash
#SBATCH --job-name=rev_r74c_cont
#SBATCH --partition=overcap,tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-5%3
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r74c_cont_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r74c_cont_%A_%a.err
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$REPO:$REPO/experiments:$ROBOT/src:$ROBOT/third_party/libero

cd "$REPO"
SEEDS=(201 202 203 204 205 206)
IDX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
SEED=${SEEDS[$IDX]}

BASE_PORT=$((24100 + (SLURM_JOB_ID % 400) * 5 + IDX * 10))
PISO=$((BASE_PORT))
PJ1=$((BASE_PORT + 1))
PJ3=$((BASE_PORT + 2))
PREP=$((BASE_PORT + 3))

PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT

wait_port() {
  for i in $(seq 1 180); do
    if (echo >/dev/tcp/127.0.0.1/$1) 2>/dev/null; then return 0; fi
    sleep 1
  done
  echo "ERROR: port $1 timeout" >&2
  return 1
}

echo "=== [PR74-C: Schedule-Matched 6-Seed Continual Isolation] seed=$SEED on $(hostname) $(date) ==="

# Atomic shared frame dump & live Qwen2.5-VL-7B router (idempotent across array tasks)
if [ ! -f results/revival/r74_audit/continual_matched_6seed/virgin_frames_manifest.json ]; then
  $LIBERO_PY -u experiments/revival_r74c_schedule_matched_continual.py --stage dump_frames
fi
if [ ! -f results/revival/r74_audit/continual_matched_6seed/live_router_qwen25_7b.json ]; then
  $SMOL_PY -u experiments/revival_r74c_schedule_matched_continual.py --stage route_live
fi

echo "=== [PR74-C Train All 4 Matched Arms] seed=$SEED $(date) ==="
$SMOL_PY -u experiments/revival_r74c_schedule_matched_continual.py --stage train_seed --seed "$SEED"

echo "=== [PR74-C Serve & Eval All 4 Matched Arms (Oracle + Live Routed)] seed=$SEED $(date) ==="
$SMOL_PY -u experiments/revival_r74c_schedule_matched_continual.py --stage serve_ckpt --arm isolated_r8_matched --seed "$SEED" --port "$PISO" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r74c_schedule_matched_continual.py --stage serve_ckpt --arm joint_1x_r96_matched --seed "$SEED" --port "$PJ1" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r74c_schedule_matched_continual.py --stage serve_ckpt --arm joint_3x_r96_matched --seed "$SEED" --port "$PJ3" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r74c_schedule_matched_continual.py --stage serve_ckpt --arm seq_replay_3x_r96_matched --seed "$SEED" --port "$PREP" &
PIDS+=($!)

wait_port "$PISO"
wait_port "$PJ1"
wait_port "$PJ3"
wait_port "$PREP"

$LIBERO_PY -u experiments/revival_r74c_schedule_matched_continual.py \
  --stage eval_seed --seed "$SEED" --port-iso "$PISO" --port-j1 "$PJ1" --port-j3 "$PJ3" --port-rep "$PREP"
echo "=== [PR74-C seed=$SEED COMPLETE] $(date) ==="
