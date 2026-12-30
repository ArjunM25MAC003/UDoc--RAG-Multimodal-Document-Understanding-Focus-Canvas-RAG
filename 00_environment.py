# Environment and run configuration
# Use the cluster's existing omnidoc environment; never replace its CUDA PyTorch.
import os, gc, re, ast, json, math, time, random, importlib.util
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

# On the cluster, keep all downloads and outputs off the home quota.
_default_output = "/scratch/m25mac003/omnidoc_outputs" if Path("/scratch/m25mac003").exists() else str(Path.home() / "omnidoc_outputs")
WORK_DIR = os.environ.get("OUTPUT_ROOT", os.environ.get("WORK_DIR", _default_output))
WORK_DIR = str(Path(WORK_DIR).expanduser().resolve())
os.environ["HF_HOME"] = str(Path(WORK_DIR) / "cache/huggingface")
os.environ["HF_DATASETS_CACHE"] = str(Path(WORK_DIR) / "cache/datasets")
os.environ["TORCH_HOME"] = str(Path(WORK_DIR) / "cache/torch")
os.environ["MPLCONFIGDIR"] = str(Path(WORK_DIR) / "cache/matplotlib")
for folder in ("checkpoints", "pdfs", "figures", "cache/huggingface", "cache/datasets", "cache/torch", "cache/matplotlib", "cache/easyocr"):
    Path(WORK_DIR, folder).mkdir(parents=True, exist_ok=True)

# Check the active environment before importing the research stack.
required = ["numpy", "pandas", "matplotlib", "torch", "torchvision", "datasets", "transformers", "peft", "pymupdf", "faiss", "rank_bm25", "networkx", "cv2", "PIL", "sklearn", "huggingface_hub"]
missing = [name for name in required if importlib.util.find_spec(name) is None]
if importlib.util.find_spec("easyocr") is None:
    print("EasyOCR is not installed; scanned pages will use visual placeholders.")
if missing:
    raise ImportError("Missing packages in the active omnidoc environment: " + ", ".join(missing) + ". Install the project's requirements.txt into that environment; do not reinstall torch or torchvision.")
try:
    from transformers import AutoModelForImageTextToText
except Exception as exc:
    # Preserve the real import error: it may be a PyTorch/CUDA compatibility issue,
    # not a missing Transformers model class. Restart the kernel after package changes.
    try:
        _transformers_version = version("transformers")
    except Exception:
        _transformers_version = "unknown"
    try:
        _torch_version = version("torch")
    except Exception:
        _torch_version = "unknown or not installed"
    raise RuntimeError(
        f"Could not import Qwen3-VL's AutoModelForImageTextToText "
        f"(transformers={_transformers_version}, torch={_torch_version}). "
        f"Original error: {type(exc).__name__}: {exc}. "
        "Check the full chained traceback and restart the kernel after changing packages."
    ) from exc

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

# FAST_CHECK controls sample sizes and training duration. Increase limits for final runs.
FAST_CHECK = os.environ.get("UDOC_FAST_CHECK", "0").strip().lower() in {"1", "true", "yes"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    GPU_NAME = torch.cuda.get_device_name(0)
    VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Allocated GPU: {GPU_NAME} | VRAM: {VRAM_GB:.1f} GiB | AMP: {AMP_DTYPE}")
else:
    GPU_NAME, VRAM_GB, AMP_DTYPE = "CPU", 0.0, torch.float32
    print("CUDA is unavailable; this is suitable for inspection only. Run training in the Slurm GPU allocation.")

def amp_context():
    """Enable mixed precision only on CUDA; CPU exploration stays warning-free."""
    return torch.autocast("cuda", dtype=AMP_DTYPE) if DEVICE.type == "cuda" else nullcontext()


# The A30 setup uses the same 4B VLM as the project evaluation script.
VLM_ID = os.environ.get("UDOC_VLM_ID", "Qwen/Qwen3-VL-4B-Instruct")
USE_4BIT_VLM = os.environ.get("UDOC_VLM_4BIT", "0") == "1"
CFG = {
    "track1_epochs": int(os.environ.get("UDOC_TRACK1_EPOCHS", 2 if FAST_CHECK else 30)),
    "track1_max_train": 32 if FAST_CHECK else None,
    "track1_max_test": 24 if FAST_CHECK else None,
    "mmlong_max_docs": 10 if FAST_CHECK else 60,
    "retriever_epochs": int(os.environ.get("UDOC_RETRIEVER_EPOCHS", 2 if FAST_CHECK else 30)),
    "retriever_checkpoint_every": int(os.environ.get("UDOC_RETRIEVER_CHECKPOINT_EVERY", 25)),
    "max_eval_qas": 40 if FAST_CHECK else 300,
    "mp_docvqa_max_samples": 24 if FAST_CHECK else 250,
    "train_ratio": 0.6,
    "text_model": "BAAI/bge-base-en-v1.5",
    "nli_model": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
}
if CFG["track1_epochs"] < 1 or CFG["retriever_epochs"] < 1:
    raise ValueError("Training epoch counts must be at least 1.")
if CFG["retriever_checkpoint_every"] < 1:
    raise ValueError("UDOC_RETRIEVER_CHECKPOINT_EVERY must be at least 1.")

def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_all(42)
print(f"Workspace: {WORK_DIR}")
print(f"VLM: {VLM_ID} | 4-bit quantization: {USE_4BIT_VLM}")
