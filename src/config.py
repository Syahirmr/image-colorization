"""Experiment configuration shared by V1 and V2 (apple-to-apple)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class ExperimentConfig:
    # data (proposal split)
    split: str = "train2017"
    data_root: str = "/content/data"
    n_train: int = 10000
    n_val: int = 2000
    n_test: int = 2000
    seed: int = 42
    img_size: int = 256
    ab_scale: float = 128.0
    # optimisation
    batch_size: int = 64
    epochs: int = 25
    lr: float = 2e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    grad_clip: float = 1.0
    use_amp: bool = True
    use_ema: bool = True
    ema_decay: float = 0.999
    # V2 loss
    lambda_perc: float = 0.1
    chroma_boost: float = 0.5
    # outputs
    out_dir: str = "/content/drive/MyDrive/TA_Colorization_Runs"
    extra: dict = field(default_factory=dict)

    def auto_batch_size(self) -> int:
        """Override batch size to 32 on T4 (16 GB) GPUs; keep 64 on A100/L4/V100."""
        try:
            import torch
            if torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0):
                self.batch_size = min(self.batch_size, 32)
        except Exception:  # pragma: no cover
            pass
        return self.batch_size

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
