"""Small helpers shared by the instance-segmentation scripts."""
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

LOSSES = ["loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg"]
RESULTS = Path("results/instance")
CACHE = Path(".cache/instance")  # git-ignored: checkpoints and large TEST exports


def seed_all(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def to_device(images, targets, device):
    images = [im.to(device, non_blocking=True) for im in images]
    targets = [{k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in t.items()}
               for t in targets]
    return images, targets


def sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, obj):
    """Write via a temporary file so an interrupted run never leaves half a JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for attempt in range(10):
        try:
            temp.replace(path)
            return
        except PermissionError:  # Windows/OneDrive can briefly lock a file
            if attempt == 9:
                raise
            time.sleep(0.25)


def environment() -> dict:
    cuda = torch.cuda.is_available()
    return {
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_memory_mb": torch.cuda.get_device_properties(0).total_memory // 2**20 if cuda else None,
        "platform": platform.platform(), "cpu": platform.processor(),
        "pet_raw_root": os.environ.get("PET_RAW_ROOT"),
    }


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
