#!/bin/bash
#SBATCH --job-name=rev_r69c_er
#SBATCH --partition=tail-lab,overcap
#SBATCH --gres=gpu:1
#SBATCH --exclude=hal,jill,walle,asimo,c3po,johnny5,t1000,tars,vicki,neo,smith,ripl-s1,eva,kipp,gideon,chomps,friday,vincent,clank,bmo,flexo,bishop,olivaw,oppy,sky1,sky2,spd-13,consu
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r69c_er_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r69c_er_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/coc/flash10/ksingara3/robot/openpi/third_party/libero:${PYTHONPATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /nethome/ksingara3/flash/flawed-composition-vlas

LIBERO_PY=/coc/flash10/ksingara3/robot/openpi/examples/libero/.venv/bin/python
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

if [ ! -f results/revival/r69_audit/embodied_reasoning/scene_manifest.json ]; then
  $LIBERO_PY experiments/revival_r69_valid_embodied_reasoning.py --stage render_scenes
fi
$QWEN35_PY experiments/revival_r69_valid_embodied_reasoning.py --stage eval_arms
