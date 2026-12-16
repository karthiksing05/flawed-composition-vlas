#!/bin/bash
#SBATCH --job-name=rev_pr39_bsan
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr39_bsan_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr39_bsan_%j.err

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
VPORT=$((13100 + (SLURM_JOB_ID % 300)))
VLA_PID=""
cleanup() { [ -n "$VLA_PID" ] && kill "$VLA_PID" 2>/dev/null || true; }
trap cleanup EXIT

echo "=== PR39-B t55 r96 Sanity Train+Eval start $(date) on $(hostname) ==="
$SMOL_PY -u experiments/revival_r39_b_sanity_and_joint_upper.py --stage train_sanity --seed 11
CKPT=$REPO/results/revival/r39_b_sanity_and_joint_upper/sanity_t55_r96_s11.pt
$SMOL_PY -u experiments/revival_r39_b_sanity_and_joint_upper.py --stage serve_ckpt --ckpt "$CKPT" --port "$VPORT" &
VLA_PID=$!
for i in $(seq 1 120); do
  if $SMOL_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$VPORT)); s.close()" 2>/dev/null; then break; fi
  sleep 2
done
$LIBERO_PY -u experiments/revival_r39_b_sanity_and_joint_upper.py --stage eval_sanity --port "$VPORT" --seed 11
echo "=== PR39-B t55 r96 Sanity COMPLETE $(date) ==="
