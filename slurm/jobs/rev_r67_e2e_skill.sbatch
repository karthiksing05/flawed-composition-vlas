#!/bin/bash
#SBATCH --job-name=rev_r67_e2e
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH --exclude=hal,jill,walle,asimo,c3po,johnny5,t1000,tars,vicki,neo,smith,ripl-s1,eva,kipp,gideon,chomps,friday,vincent,clank,bmo,flexo,bishop,olivaw,oppy,sky1,sky2,spd-13
#SBATCH --cpus-per-task=2
#SBATCH --mem=36G
#SBATCH --time=00:20:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r67_e2e_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r67_e2e_%j.err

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
echo "=== [R67 Stage 2: Skill-Conditioned Zero-Metadata E2E] on $(hostname) $(date) ==="
"$QWEN35_PY" -u experiments/revival_r67_unified_epistemic_contracts.py --stage e2e_skill_grounded
echo "=== [R67-S2 COMPLETE] $(date) ==="
