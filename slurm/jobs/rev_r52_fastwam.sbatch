#!/bin/bash
#SBATCH --job-name=rev_r52_fwam
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2,conroy,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r52_fwam_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r52_fwam_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
WAM_PY=/coc/flash10/ksingara3/robot/wam/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
PORT=$((19750 + (SLURM_JOB_ID % 800)))
for USE_VFR in 0 1; do
  echo "=== [PR52 FastWAM] use_vf_rua=$USE_VFR on $(hostname) $(date) ==="
  $WAM_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode serve_fastwam --model_tag fastwam --port "$PORT" &
  PID=$!
  for i in $(seq 1 180); do
    if $LIBERO_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$PORT)); s.close()" 2>/dev/null; then break; fi
    sleep 2
  done
  if [ "$USE_VFR" = "1" ]; then
    $LIBERO_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode eval_client --model_tag fastwam --port "$PORT" --chunk_exec 8 --use_vf_rua
  else
    $LIBERO_PY -u experiments/revival_r52_libero4suite_benchmark.py --mode eval_client --model_tag fastwam --port "$PORT" --chunk_exec 8
  fi
  wait $PID || true
done
echo "=== PR52 FASTWAM + VF-RUA(FASTWAM) COMPLETE $(date) ==="
