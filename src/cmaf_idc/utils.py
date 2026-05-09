import random
import numpy as np
import torch
from pathlib import Path
import json


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path):
    path = Path(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_checkpoint(path, device):
    # PyTorch >=2.6 may use weights_only=True by default.
    # The checkpoint is assumed to be created locally by this project.
    return torch.load(path, map_location=device, weights_only=False)
