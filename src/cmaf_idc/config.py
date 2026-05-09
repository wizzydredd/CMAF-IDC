from dataclasses import dataclass
from pathlib import Path
import torch

LABEL_NAMES = {
    0: "benign",
    1: "malignant",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class RuntimeConfig:
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    seed: int = 42

    @property
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
