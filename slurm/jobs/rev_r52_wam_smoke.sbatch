#!/bin/bash
#SBATCH --job-name=rev_r52_smoke
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r52_smoke_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r52_smoke_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
WAM_PY=/coc/flash10/ksingara3/robot/wam/.venv/bin/python
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"

echo "=== [1/3] LaWAM REL-680 Cognitive Audit on $(hostname) $(date) ==="
if [ ! -f results/revival/r52_wam_benchmark/lawam_rel680_audit.json ]; then
  $WAM_PY -u experiments/revival_r52_wam_smoke.py --mode lawam_rel680
else
  echo "  (already completed: results/revival/r52_wam_benchmark/lawam_rel680_audit.json)"
fi

echo "=== [2/3] LaWAM Live LIBERO Smoke Test $(date) ==="
PORT1=$((19520 + (SLURM_JOB_ID % 1000)))
$WAM_PY -u experiments/revival_r52_wam_smoke.py --mode serve_lawam --port $PORT1 &
SRV1=$!
for i in $(seq 1 120); do
  if $LIBERO_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT1)); s.close()" 2>/dev/null; then
    break
  fi
  sleep 2
done
$LIBERO_PY -u experiments/revival_r52_wam_smoke.py --mode client_smoke --port $PORT1 --model_tag lawam --n_eps 2
wait $SRV1 || true

echo "=== [3/3] FastWAM Live LIBERO Smoke Test $(date) ==="
PORT2=$((PORT1 + 1))
$WAM_PY -u experiments/revival_r52_wam_smoke.py --mode serve_fastwam --port $PORT2 &
SRV2=$!
for i in $(seq 1 120); do
  if $LIBERO_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT2)); s.close()" 2>/dev/null; then
    break
  fi
  sleep 2
done
$LIBERO_PY -u experiments/revival_r52_wam_smoke.py --mode client_smoke --port $PORT2 --model_tag fastwam --n_eps 2
wait $SRV2 || true

echo "=== WAM SMOKE + LAWAM REL-680 COMPLETE $(date) ==="
