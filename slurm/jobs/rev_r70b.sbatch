#!/bin/bash
#SBATCH --job-name=rev_r70b_cont
#SBATCH --partition=overcap,tail-lab
#SBATCH --gres=gpu:1
#SBATCH --exclude=hal,jill,walle,asimo,c3po,johnny5,t1000,tars,vicki,neo,smith,ripl-s1,eva,kipp,gideon,chomps,friday,vincent,clank,bmo,flexo,bishop,olivaw,oppy,sky1,sky2,spd-13,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-2%3
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70b_cont_%A_%a.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70b_cont_%A_%a.err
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
SEEDS=(101 112 123)
IDX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
SEED=${SEEDS[$IDX]}

BASE_PORT=$((23100 + (SLURM_JOB_ID % 500) * 4 + IDX * 10))
PL4=$((BASE_PORT))
PJ1=$((BASE_PORT + 1))
PJ3=$((BASE_PORT + 2))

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

echo "=== [PR70-B: Unscreened 12-Skill Symmetric Continual Audit] seed=$SEED on $(hostname) $(date) ==="
$SMOL_PY -u experiments/revival_r70b_continual_clean.py --stage serve_ckpt_sym --arm l4_skills_r8 --seed "$SEED" --port "$PL4" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r70b_continual_clean.py --stage serve_ckpt_sym --arm joint_12_1x_r96 --seed "$SEED" --port "$PJ1" &
PIDS+=($!)
$SMOL_PY -u experiments/revival_r70b_continual_clean.py --stage serve_ckpt_sym --arm joint_12_3x_r96 --seed "$SEED" --port "$PJ3" &
PIDS+=($!)

wait_port "$PL4"
wait_port "$PJ1"
wait_port "$PJ3"

$LIBERO_PY -u experiments/revival_r70b_continual_clean.py \
  --stage eval_seed --seed "$SEED" --port-l4 "$PL4" --port-j1 "$PJ1" --port-j3 "$PJ3"
echo "=== [PR70-B seed=$SEED COMPLETE] $(date) ==="
