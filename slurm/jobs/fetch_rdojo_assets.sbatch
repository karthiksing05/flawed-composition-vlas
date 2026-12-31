#!/bin/bash
#SBATCH --job-name=rdojo_assets
#SBATCH --partition=overcap
#SBATCH --account=overcap
#SBATCH --qos=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rdojo_assets_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rdojo_assets_%j.err
set -euo pipefail
export CONDA_PKGS_DIRS=/coc/flash10/ksingara3/robot/.conda-pkgs
export TMPDIR=/coc/flash10/ksingara3/robot/.tmp
/nethome/ksingara3/flash/miniconda3/bin/conda install -y -p /coc/flash10/ksingara3/robot/venvs/robodojo -c conda-forge git-lfs
export PATH="/coc/flash10/ksingara3/robot/venvs/robodojo/bin:$PATH"
export HF_TOKEN="$(cat ~/.cache/huggingface/token)"
cd /coc/flash10/ksingara3/robot/robodojo
bash scripts/init_assets.sh
echo "=== [RoboDojo Assets COMPLETE] $(date) ==="
