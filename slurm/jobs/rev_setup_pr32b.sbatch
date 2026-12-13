#!/bin/bash
#SBATCH --job-name=rev_setup_pr32b
#SBATCH --partition=tail-lab
#SBATCH --account=tail-lab
#SBATCH --qos=short
#SBATCH --gres=gpu:a40:1
#SBATCH --exclude=bishop,spd-13,gundam,chappie,voltron,sky1,sky2
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_setup_pr32b_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/slurm/logs/rev_setup_pr32b_%j.err

set -euo pipefail
OVLA_PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export PYTHONUNBUFFERED=1

echo "=== PR32-B Setup: Download & Inspect Pre-BC Prismatic-7B + OpenVLA-OFT start $(date) on $(hostname) ==="

$OVLA_PY -u -c '
import os, json, torch
from huggingface_hub import hf_hub_download, snapshot_download

# 1. Download Pre-BC Prismatic-7B (exact parent of OpenVLA-7B: prism-dinosiglip-224px+7b)
p_cfg = hf_hub_download("TRI-ML/prismatic-vlms", "prism-dinosiglip-224px+7b/config.json", token=False)
p_ckpt = hf_hub_download("TRI-ML/prismatic-vlms", "prism-dinosiglip-224px+7b/checkpoints/latest-checkpoint.pt", token=False)
print("PRISMATIC_CFG:", p_cfg)
print("PRISMATIC_CKPT:", p_ckpt, "size_gb=", round(os.path.getsize(p_ckpt) / 1e9, 2))
sd = torch.load(p_ckpt, map_location="cpu", weights_only=False)
print("PRISMATIC top keys:", list(sd.keys()))
if "model" in sd:
    print("PRISMATIC model subkeys:", {k: len(v) for k, v in sd["model"].items()})
    for subk, subv in sd["model"].items():
        print(f"  sub={subk} sample={list(subv.keys())[:6]}")
del sd

# 2. Download OpenVLA-OFT LIBERO-Goal checkpoint
oft_dir = snapshot_download("moojink/openvla-7b-oft-finetuned-libero-goal", token=False)
print("OFT_DIR:", oft_dir)
print("OFT files:", sorted(os.listdir(oft_dir)))
if os.path.exists(os.path.join(oft_dir, "config.json")):
    cfg = json.load(open(os.path.join(oft_dir, "config.json")))
    print("OFT config keys:", {k: cfg.get(k) for k in ("model_type", "auto_map", "num_images_in_input", "action_dim", "chunk_size") if k in cfg})
'
echo "=== PR32-B Setup COMPLETE $(date) ==="
