"""ImageNet-pretrained ResNet-50 breed classifier and its command line runner."""

import argparse
import os
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from src.deep_classification.shared.config import Protocol, TrainingConfig
from src.deep_classification.shared.data import PetClassificationDataset
from src.deep_classification.shared.search import run_initial_search
from src.deep_classification.shared.trainer import train_model
from src.deep_classification.shared.transforms import train_transform, val_transform
from src.deep_classification.shared.utils import make_loader, seed_everything


class ResNet50Classifier(nn.Module):
    weights_name = "ResNet50_Weights.IMAGENET1K_V2"

    def __init__(self, num_classes: int = 37, freeze_mode: str = "last_stage",
                 dropout: float = 0.0, pretrained: bool = True):
        super().__init__()

        if num_classes < 2 or freeze_mode not in {"head_only", "last_stage", "full"}:
            raise ValueError("Invalid class count or freeze mode")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.model = resnet50(
            weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )

        self.model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.model.fc.in_features, num_classes)
        )

        self.freeze_mode = freeze_mode

        if freeze_mode != "full":
            self.model.requires_grad_(False)
            self.model.fc.requires_grad_(True)

            if freeze_mode == "last_stage":
                self.model.layer4.requires_grad_(True)

    def forward(self, images):
        return self.model(images)

    def set_frozen_stages_eval(self):
        """Keep frozen BatchNorm running statistics fixed during training."""

        if self.freeze_mode != "full":
            for stage in (
                self.model.conv1,
                self.model.bn1,
                self.model.layer1,
                self.model.layer2,
                self.model.layer3
            ):
                stage.eval()

            if self.freeze_mode == "head_only":
                self.model.layer4.eval()


def build_resnet50(num_classes: int = 37, freeze_mode: str = "last_stage",
                   dropout: float = 0.0, pretrained: bool = True):
    """Use pretrained=True for training; False only when restoring a full checkpoint."""

    return ResNet50Classifier(
        num_classes,
        freeze_mode,
        dropout,
        pretrained
    )


def _loaders(config: TrainingConfig, raw_root: Path, manifest_dir: Path,
             workers: int = 0, limit: int | None = None):

    p, h = config.protocol, config.hyperparameters

    train = PetClassificationDataset(
        "train",
        raw_root,
        manifest_dir,
        train_transform(p.input_size, h.augmentation_strength),
        limit
    )

    val = PetClassificationDataset(
        "val",
        raw_root,
        manifest_dir,
        val_transform(p.input_size),
        limit
    )

    return (
        make_loader(train, h.batch_size, True, p.seed, workers),
        make_loader(val, h.batch_size, False, p.seed, workers)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "--single",
        action="store_true",
        help="one default 12-epoch trial"
    )

    mode.add_argument(
        "--grid",
        action="store_true",
        help="eight fresh initial trials with a maximum of 12 epochs each"
    )

    mode.add_argument(
        "--smoke",
        action="store_true",
        help="four TRAIN and VAL images, one epoch"
    )

    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(os.environ.get("PET_RAW_ROOT", "data/raw"))
    )

    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("data/manifests")
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/deep_classification/resnet50")
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        choices=(16, 32),
        default=32,
        help="shared classifier batch size; use 16 only by team agreement"
    )

    args = parser.parse_args()

    if args.workers < 0:
        parser.error("workers cannot be negative")

    root = args.output_root

    # Use the agreed shared maximum budget of 12 epochs.
    config = TrainingConfig(
        "resnet50",
        root / (
            "initial_search" if args.grid else
            "smoke" if args.smoke else
            "single_trial"
        ),
        trial_id="smoke" if args.smoke else "single",
        protocol=Protocol(epochs=12),
    )

    # Apply the selected batch size.
    config = replace(
        config,
        hyperparameters=replace(
            config.hyperparameters,
            batch_size=args.batch_size
        )
    )

    # Smoke mode is a functional test, not a real training experiment.
    if args.smoke:
        config = replace(
            config,
            protocol=replace(
                config.protocol,
                epochs=1
            ),
            hyperparameters=replace(
                config.hyperparameters,
                batch_size=2
            )
        )

    loader_factory = lambda c: _loaders(
        c,
        args.raw_root,
        args.manifest_dir,
        args.workers,
        4 if args.smoke else None
    )

    model_factory = lambda c: build_resnet50(
        c.protocol.num_classes,
        c.hyperparameters.freeze_mode,
        c.hyperparameters.dropout
    )

    if args.grid:
        result = run_initial_search(
            model_factory,
            loader_factory,
            config
        )

        print("Winner:", result["winner"])

    else:
        seed_everything(config.protocol.seed)

        loaders = loader_factory(config)
        model = model_factory(config)

        print(train_model(model, *loaders, config))


if __name__ == "__main__":
    main()