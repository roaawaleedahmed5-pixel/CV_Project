"""ImageNet-pretrained Swin-Tiny breed classifier and its command line runner."""

import argparse
import os
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torchvision.models import Swin_T_Weights, swin_t

from src.deep_classification.shared.config import Protocol, TrainingConfig
from src.deep_classification.shared.data import PetClassificationDataset
from src.deep_classification.shared.search import INITIAL_GRID, LAPTOP_GRID, run_initial_search
from src.deep_classification.shared.trainer import train_model
from src.deep_classification.shared.transforms import train_transform, val_transform
from src.deep_classification.shared.utils import make_loader, seed_everything


class SwinTinyClassifier(nn.Module):
    weights_name = "Swin_T_Weights.IMAGENET1K_V1"

    def __init__(self, num_classes: int = 37, freeze_mode: str = "last_stage",
                 dropout: float = 0.0, pretrained: bool = True):
        super().__init__()
        if num_classes < 2 or freeze_mode not in {"head_only", "last_stage", "full"}:
            raise ValueError("Invalid class count or freeze mode")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.model = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
        self.model.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(768, num_classes))
        self.freeze_mode = freeze_mode
        if freeze_mode != "full":
            self.model.requires_grad_(False)
            self.model.head.requires_grad_(True)
            if freeze_mode == "last_stage":
                # Feature 6 merges patches into the last stage; feature 7 is its blocks.
                self.model.features[6:].requires_grad_(True)
                self.model.norm.requires_grad_(True)

    def forward(self, images):
        return self.model(images)

    def set_frozen_stages_eval(self):
        """Call after model.train() so frozen stochastic-depth blocks stay in eval mode."""
        if self.freeze_mode == "head_only":
            self.model.features.eval()
            self.model.norm.eval()
        elif self.freeze_mode == "last_stage":
            for stage in self.model.features[:6]:
                stage.eval()


def build_swin_tiny(num_classes: int = 37, freeze_mode: str = "last_stage",
                    dropout: float = 0.0, pretrained: bool = True):
    """Use pretrained=True for training; False only when restoring a full checkpoint."""
    return SwinTinyClassifier(num_classes, freeze_mode, dropout, pretrained)


def _loaders(config: TrainingConfig, raw_root: Path, manifest_dir: Path,
             workers: int = 0, limit: int | None = None):
    p, h = config.protocol, config.hyperparameters
    train = PetClassificationDataset("train", raw_root, manifest_dir,
                                     train_transform(p.input_size, h.augmentation_strength), limit)
    val = PetClassificationDataset("val", raw_root, manifest_dir, val_transform(p.input_size), limit)
    return (make_loader(train, h.batch_size, True, p.seed, workers),
            make_loader(val, h.batch_size, False, p.seed, workers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--single", action="store_true", help="one default 30-epoch trial")
    mode.add_argument("--grid", action="store_true", help="eight fresh initial trials")
    mode.add_argument("--laptop-grid", action="store_true",
                      help="two full-data, last-stage trials with a 12-epoch CPU budget")
    mode.add_argument("--laptop-trial", type=int, choices=(2, 3, 4, 6, 7, 8), metavar="N",
                      help="one remaining original-grid trial at 12 epochs (N: 2,3,4,6,7,8)")
    mode.add_argument("--smoke", action="store_true", help="four TRAIN and VAL images, one epoch")
    parser.add_argument("--raw-root", type=Path,
                        default=Path(os.environ.get("PET_RAW_ROOT", "data/raw")))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("results/deep_classification/swin_tiny"))
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, choices=(16, 32), default=32,
                        help="shared classifier batch size; use 16 only by team agreement")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("workers cannot be negative")
    root = args.output_root
    folder = ("initial_search" if args.grid else "laptop_search" if args.laptop_grid
              else "laptop_remaining_search" if args.laptop_trial else "smoke" if args.smoke
              else "single_trial")
    trial_id = f"trial_{args.laptop_trial:02d}" if args.laptop_trial else "smoke" if args.smoke else "single"
    output = root / folder / trial_id if args.laptop_trial else root / folder
    config = TrainingConfig("swin_tiny", output, trial_id=trial_id,
                            protocol=Protocol(epochs=12) if args.laptop_grid or args.laptop_trial
                            else Protocol())
    h = replace(config.hyperparameters, batch_size=args.batch_size)
    if args.laptop_trial:
        lr, weight_decay, freeze_mode = INITIAL_GRID[args.laptop_trial - 1]
        h = replace(h, lr=lr, weight_decay=weight_decay, freeze_mode=freeze_mode)
    config = replace(config, hyperparameters=h)
    if args.smoke:
        config = replace(config, protocol=replace(config.protocol, epochs=1),
                         hyperparameters=replace(config.hyperparameters, batch_size=2))
    loader_factory = lambda c: _loaders(c, args.raw_root, args.manifest_dir,
                                        args.workers, 4 if args.smoke else None)
    model_factory = lambda c: build_swin_tiny(c.protocol.num_classes,
                                              c.hyperparameters.freeze_mode,
                                              c.hyperparameters.dropout)
    if args.grid or args.laptop_grid:
        result = run_initial_search(model_factory, loader_factory, config,
                                    grid=LAPTOP_GRID if args.laptop_grid else INITIAL_GRID)
        print("Winner:", result["winner"])
    else:
        seed_everything(config.protocol.seed)
        loaders = loader_factory(config)
        model = model_factory(config)
        print(train_model(model, *loaders, config))


if __name__ == "__main__":
    main()
