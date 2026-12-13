#!/bin/bash
#SBATCH --job-name=rev_setup_pr32b2
#SBATCH --partition=tail-lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --output=/nethome/ksingara3/flash/flawed-composition-vlas/logs/rev_setup_pr32b2_%j.out
#SBATCH --error=/nethome/ksingara3/flash/flawed-composition-vlas/logs/rev_setup_pr32b2_%j.err

set -euo pipefail
export HF_HOME=/coc/flash10/ksingara3/robot/data/hf/home
export HUGGINGFACE_HUB_CACHE=/coc/flash10/ksingara3/robot/data/hf/home/hub
export HF_HUB_DISABLE_TELEMETRY=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true

PY=/coc/flash10/ksingara3/robot/openvla/.venv/bin/python

$PY - <<'EOF'
import os, torch, timm, safetensors.torch
from huggingface_hub import HfApi, hf_hub_download

api = HfApi(token=False)
timm_sds = {}
for mname in ("vit_large_patch14_reg4_dinov2.lvd142m", "vit_so400m_patch14_siglip_224"):
    cfg = timm.get_pretrained_cfg(mname)
    repo = cfg.hf_hub_id
    files = api.list_repo_files(repo)
    fname = next((f for f in ("model.safetensors", "open_clip_model.safetensors", "pytorch_model.bin", "open_clip_pytorch_model.bin") if f in files), cfg.hf_hub_filename)
    p = hf_hub_download(repo_id=repo, filename=fname, token=False)
    sd = safetensors.torch.load_file(p) if p.endswith(".safetensors") else torch.load(p, map_location="cpu", weights_only=False)
    # Strip visual.trunk. prefix if OpenCLIP checkpoint
    if any(k.startswith("visual.trunk.") for k in sd):
        sd = {k[len("visual.trunk."):]: v for k, v in sd.items() if k.startswith("visual.trunk.")}
    timm_sds[mname] = sd
    print(f"DOWNLOADED {mname} ({repo}/{fname}): {p} ({len(sd)} tensors)", flush=True)

oft_dir = "/coc/flash10/ksingara3/robot/data/hf/home/hub/models--moojink--openvla-7b-oft-finetuned-libero-goal/snapshots/c2d0f9fbbd82674683b397ff923168a12f6a307b"
for fn in ("action_head--50000_checkpoint.pt", "proprio_projector--50000_checkpoint.pt"):
    sd = torch.load(os.path.join(oft_dir, fn), map_location="cpu", weights_only=False)
    print(f"\n=== {fn} ({type(sd)}) ===", flush=True)
    if isinstance(sd, dict):
        for k, v in sd.items():
            shape = tuple(v.shape) if hasattr(v, "shape") else type(v)
            print(f"  {k}: {shape}", flush=True)

# Verify exact 1-to-1 key alignment between OpenVLA-7B and Pre-BC Prismatic-7B + frozen timm DINOv2/SigLIP
from transformers import AutoModelForVision2Seq
ovla_path = "/coc/flash10/ksingara3/robot/data/hf/home/hub/models--openvla--openvla-7b-finetuned-libero-goal/snapshots/fa5ae1e7509348889295bba8e08621d8b55e9baf"
prism_pt = "/coc/flash10/ksingara3/robot/data/hf/home/hub/models--TRI-ML--prismatic-vlms/snapshots/a3ba8a19c453a82eaf5a3fb1e699dd9e441f0a12/prism-dinosiglip-224px+7b/checkpoints/latest-checkpoint.pt"

m = AutoModelForVision2Seq.from_pretrained(ovla_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True, local_files_only=True)
print("\n=== OpenVLA vision_backbone sample keys ===", flush=True)
vk = list(m.vision_backbone.state_dict().keys())
print(f"Total vision keys: {len(vk)}", flush=True)
print("featurizer head:", [k for k in vk if k.startswith("featurizer.")][:8])
print("fused_featurizer head:", [k for k in vk if k.startswith("fused_featurizer.")][:8])
print("projector keys:", list(m.projector.state_dict().keys()))
print("lm keys count:", len(m.language_model.state_dict()))

# Compare timm keys with featurizer and fused_featurizer
dino_sd = timm_sds["vit_large_patch14_reg4_dinov2.lvd142m"]
sig_sd = timm_sds["vit_so400m_patch14_siglip_224"]
feat_sd = m.vision_backbone.featurizer.state_dict()
fused_sd = m.vision_backbone.fused_featurizer.state_dict()
print("featurizer matched in dino_sd:", sum(1 for k in feat_sd if k in dino_sd), "/", len(feat_sd))
print("featurizer missing:", [k for k in feat_sd if k not in dino_sd][:10])
print("fused_featurizer matched in sig_sd:", sum(1 for k in fused_sd if k in sig_sd), "/", len(fused_sd))
print("fused_featurizer missing:", [k for k in fused_sd if k not in sig_sd][:10])
# Check L2 drift of vision weights between OpenVLA and pretrained timm
dino_diffs = [float((feat_sd[k].float() - dino_sd[k].float()).norm()) for k in feat_sd if k in dino_sd and feat_sd[k].shape == dino_sd[k].shape]
sig_diffs = [float((fused_sd[k].float() - sig_sd[k].float()).norm()) for k in fused_sd if k in sig_sd and fused_sd[k].shape == sig_sd[k].shape]
print(f"DINOv2 mean tensor L2 diff (OpenVLA vs timm): {sum(dino_diffs)/len(dino_diffs):.4f}, max={max(dino_diffs):.4f}")
print(f"SigLIP mean tensor L2 diff (OpenVLA vs timm): {sum(sig_diffs)/len(sig_diffs):.4f}, max={max(sig_diffs):.4f}")

# Check Prismatic projector + LLM
psd = torch.load(prism_pt, map_location="cpu", weights_only=False)["model"]
proj_map = {
    "fc1.weight": "projector.0.weight", "fc1.bias": "projector.0.bias",
    "fc2.weight": "projector.2.weight", "fc2.bias": "projector.2.bias",
    "fc3.weight": "projector.4.weight", "fc3.bias": "projector.4.bias",
}
p_diffs = []
for ok, pk in proj_map.items():
    ov = m.projector.state_dict()[ok].float()
    pv = psd["projector"][pk].float()
    assert ov.shape == pv.shape, f"Shape mismatch {ok}: {ov.shape} vs {pv.shape}"
    p_diffs.append(float((ov - pv).norm()))
print(f"Projector matched 6/6, mean L2 diff: {sum(p_diffs)/len(p_diffs):.4f}")

lm_sd = m.language_model.state_dict()
lm_matched, lm_diffs = 0, []
for ok, ov in lm_sd.items():
    pk = "llm." + ok
    if pk in psd["llm_backbone"] and ov.shape == psd["llm_backbone"][pk].shape:
        lm_matched += 1
        lm_diffs.append(float((ov.float() - psd["llm_backbone"][pk].float()).norm()))
print(f"LLM matched {lm_matched}/{len(lm_sd)}, mean L2 diff: {sum(lm_diffs)/len(lm_diffs):.4f}")
EOF
