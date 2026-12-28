#!/bin/bash
#SBATCH --job-name=rev_r69d_vm
#SBATCH --partition=overcap
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --requeue
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r69d_vm_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_r69d_vm_%j.err
set -euo pipefail
export PYTHONUNBUFFERED=1
cd /nethome/ksingara3/flash/flawed-composition-vlas
QWEN35_PY=/coc/flash10/ksingara3/robot/qwen35/.venv/bin/python
$QWEN35_PY experiments/revival_r69_view_matched_and_audit.py
