#!/bin/bash
#SBATCH --job-name=rev_r70e_cv_sym
#SBATCH --partition=overcap,tail-lab
#SBATCH --gres=gpu:1
#SBATCH --exclude=hal,jill,walle,asimo,c3po,johnny5,t1000,tars,vicki,neo,smith,ripl-s1,eva,kipp,gideon,chomps,friday,vincent,clank,bmo,flexo,bishop,olivaw,oppy,sky1,sky2,spd-13,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70e_cv_sym_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r70e_cv_sym_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/coc/flash10/ksingara3/robot/openpi/third_party/libero:${PYTHONPATH:-}
cd /nethome/ksingara3/flash/flawed-composition-vlas

QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
SMOL_PY=/coc/flash10/ksingara3/robot/smolvla/.venv/bin/python
LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python

echo "=== [PR70-E] Stage 1: Strict Nested-CV 10-Room Verifier Export on $(hostname) $(date) ==="
$QWEN35_PY -u experiments/revival_r70e_unbiased_cv_and_sym_prompt.py --stage nested_cv

echo "=== [PR70-E] Stage 2: Render 12 Latin-Square LIBERO-90 Scenes $(date) ==="
$LIBERO_PY -u experiments/revival_r70e_unbiased_cv_and_sym_prompt.py --stage render_latin_scenes

echo "=== [PR70-E] Stage 3a: Symmetric Sec. 2.3 Control (Qwen3.5-9B & 4B) $(date) ==="
$QWEN35_PY -u experiments/revival_r70e_unbiased_cv_and_sym_prompt.py --stage sym_latin --tiers qwen35_9b,qwen35_4b

echo "=== [PR70-E] Stage 3b: Symmetric Sec. 2.3 Control (Qwen2.5-VL-7B) $(date) ==="
$SMOL_PY -u experiments/revival_r70e_unbiased_cv_and_sym_prompt.py --stage sym_latin --tiers qwen25_7b

echo "=== [PR70-E COMPLETE] $(date) ==="
