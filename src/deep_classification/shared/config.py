"""Explicit, JSON-serialisable training protocol and search settings."""

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Protocol:
    num_classes: int = 37
    input_size: int = 224
    epochs: int = 30
    patience: int = 7
    seed: int = 42
    optimizer: str = "AdamW"
    adamw_betas: tuple[float, float] = (0.9, 0.999)
    adamw_eps: float = 1e-8
    scheduler: str = "CosineAnnealingLR"
    eta_min: float = 1e-6
    loss: str = "CrossEntropyLoss"
    precision: str = "cuda_amp"


@dataclass
class Hyperparameters:
    lr: float = 1e-4
    weight_decay: float = 1e-2
    batch_size: int = 32
    dropout: float = 0.0
    label_smoothing: float = 0.0
    augmentation_strength: float = 1.0
    freeze_mode: str = "last_stage"


@dataclass
class TrainingConfig:
    model_name: str
    output_dir: Path
    trial_id: str = "single"
    protocol: Protocol = field(default_factory=Protocol)
    hyperparameters: Hyperparameters = field(default_factory=Hyperparameters)

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        p, h = self.protocol, self.hyperparameters
        if p.num_classes < 2 or p.input_size < 1 or p.epochs < 1 or p.patience < 1:
            raise ValueError("Invalid fixed training protocol")
        if p.optimizer != "AdamW" or p.scheduler != "CosineAnnealingLR" or p.loss != "CrossEntropyLoss":
            raise ValueError("This shared trainer supports AdamW, cosine scheduling and cross entropy")
        if (len(p.adamw_betas) != 2 or not all(0 <= beta < 1 for beta in p.adamw_betas)
                or p.adamw_eps <= 0):
            raise ValueError("Invalid AdamW betas or epsilon")
        if p.precision not in {"cuda_amp", "full"} or not 0 <= p.eta_min < h.lr:
            raise ValueError("Invalid precision or eta_min")
        if h.lr <= 0 or h.weight_decay < 0 or h.batch_size < 1:
            raise ValueError("Invalid optimizer or batch settings")
        if not 0 <= h.dropout < 1 or not 0 <= h.label_smoothing < 1 or h.augmentation_strength < 0:
            raise ValueError("Invalid dropout, smoothing or augmentation strength")
        if h.freeze_mode not in {"head_only", "last_stage", "full"}:
            raise ValueError("Unknown freeze mode")

    def as_dict(self) -> dict:
        result = asdict(self)
        result["output_dir"] = str(self.output_dir)
        return result
