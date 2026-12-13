#!/bin/bash
#SBATCH --job-name=rev_pr32_b_mot
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr32_b_mot_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_pr32_b_mot_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
ROBOT=/coc/flash10/ksingara3/robot/openpi
OVLA_PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python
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
LORA_PT=results/revival/r32_b_cognitive_erosion/lora_weights__stage2_openvla_libero__s7.pt

run_pair() {
  local tag=$1
  local lora_arg=$2
  local port=$((10600 + (SLURM_JOB_ID % 250) + (${#tag} % 11)))
  echo "=== Live LIBERO-Goal Motor Eval: $tag (port=$port) ==="
  if [ -n "$lora_arg" ]; then
    $OVLA_PY -u experiments/revival_r32_b_cognitive_erosion_and_oft.py --stage serve_openvla_motor --port "$port" --lora-ckpt "$lora_arg" &
  else
    $OVLA_PY -u experiments/revival_r32_b_cognitive_erosion_and_oft.py --stage serve_openvla_motor --port "$port" &
  fi
  local spid=$!
  for i in $(seq 1 120); do
    if $OVLA_PY -c "import socket; s=socket.socket(); s.connect(('127.0.0.1',$port)); s.close()" 2>/dev/null; then
      break
    fi
    sleep 2
  done
  $LIBERO_PY -u experiments/revival_r32_b_cognitive_erosion_and_oft.py --stage client_openvla_motor --port "$port" --tag "$tag" --n-starts 3
  kill "$spid" 2>/dev/null || true
  wait "$spid" 2>/dev/null || true
}

run_pair "base_openvla" ""
run_pair "refusal_lora_openvla" "$LORA_PT"
echo "=== PR32-B Live Motor Drop COMPLETE $(date) ==="
