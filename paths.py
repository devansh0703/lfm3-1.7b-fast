"""Shared path/config helpers for the LFM3 fast engine."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_ID = os.environ.get("LFM3_MODEL_ID", "LiquidAI/LFM3-1.7B")
WEIGHTS_REPO = os.environ.get("LFM3_WEIGHTS_REPO", "devansh0703/lfm3-1.7b-fast")
WEIGHTS_FILES = ("lfm3_zp4g64.safetensors", "lfm3_fp8.safetensors")


def model_snapshot():
    """Return the local snapshot dir of the base model, downloading it if needed."""
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(MODEL_ID, local_files_only=True)
    except Exception:
        return snapshot_download(MODEL_ID)


def weight_path(name, required=True):
    """Find a weight file in LFM3_WEIGHTS_DIR, then the repo root, then the HF Hub repo."""
    env_dir = os.environ.get("LFM3_WEIGHTS_DIR")
    candidates = ([os.path.join(env_dir, name)] if env_dir else []) + [os.path.join(ROOT, name)]
    for p in candidates:
        if os.path.exists(p):
            return p
    if not required:
        return None
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=WEIGHTS_REPO, filename=name)
