#!/bin/bash
#SBATCH --job-name=rev_r63_scale
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH --exclude=hal,jill,walle,asimo,c3po,johnny5,t1000,tars,vicki,neo,smith,ripl-s1,eva,kipp,gideon,chomps,friday,vincent,clank,bmo,flexo,bishop,olivaw,oppy,sky1,sky2,spd-13
#SBATCH --cpus-per-task=2
#SBATCH --mem=36G
#SBATCH --time=00:25:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r63_scale_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r63_scale_%j.err

set -euo pipefail
REPO=/nethome/ksingara3/flash/flawed-composition-vlas
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python

export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO"
echo "=== [R63 S2 Scale & RL-RUA Ladder (Remaining 4 Models)] on $(hostname) $(date) ==="
"$QWEN35_PY" -u experiments/revival_r63_s2_scale_and_rl_rua.py --models qwen3_vl_2b,qwen35_4b,fast_rua_4b,neso_4b,qwen35_9b,fast_rua_9b
echo "=== [R63 COMPLETE] $(date) ==="
