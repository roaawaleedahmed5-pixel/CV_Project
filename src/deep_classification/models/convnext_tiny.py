"""ImageNet-pretrained ConvNeXt-Tiny breed classifier and local training runner."""

import argparse
import os
from dataclasses import replace
from pathlib import Path

from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from src.deep_classification.shared.config import Protocol, TrainingConfig
from src.deep_classification.shared.data import PetClassificationDataset
from src.deep_classification.shared.search import run_initial_search, run_winner_search, tuning_candidates
from src.deep_classification.shared.trainer import train_model
from src.deep_classification.shared.transforms import train_transform, val_transform
from src.deep_classification.shared.utils import choose_device, make_loader, seed_everything


class ConvNeXtTinyClassifier(nn.Module):
    weights_name = "ConvNeXt_Tiny_Weights.IMAGENET1K_V1"

    def __init__(self, num_classes: int = 37, freeze_mode: str = "last_stage",
                 dropout: float = 0.0, pretrained: bool = True):
        super().__init__()
        if num_classes < 2 or freeze_mode not in {"head_only", "last_stage", "full"}:
            raise ValueError("Invalid class count or freeze mode")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = convnext_tiny(weights=weights)
        in_features = self.model.classifier[-1].in_features
        # Keep the pretrained head normalization and replace the ImageNet projection.
        self.model.classifier[-1] = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_features, num_classes)
        )
        self.freeze_mode = freeze_mode
        if freeze_mode != "full":
            self.model.features.requires_grad_(False)
            if freeze_mode == "last_stage":
                # The final downsampling layer and the blocks it feeds.
                self.model.features[-2:].requires_grad_(True)

    def forward(self, images):
        return self.model(images)

    def set_frozen_stages_eval(self):
        """Keep frozen stochastic-depth blocks deterministic after model.train()."""
        if self.freeze_mode == "head_only":
            self.model.features.eval()
        elif self.freeze_mode == "last_stage":
            for stage in self.model.features[:-2]:
                stage.eval()


def build_convnext_tiny(num_classes: int = 37, freeze_mode: str = "last_stage",
                        dropout: float = 0.0, pretrained: bool = True):
    """Build the model with pretrained weights or reconstruct a saved state dict."""
    return ConvNeXtTinyClassifier(num_classes, freeze_mode, dropout, pretrained)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--grid", action="store_true", help="eight shared initial trials")
    mode.add_argument("--tune", action="store_true", help="12 winner-only random trials")
    mode.add_argument("--tuning-smoke", action="store_true", help="GPU check using the first tuning settings")
    mode.add_argument("--smoke", action="store_true", help="four images per split, one epoch")
    parser.add_argument("--raw-root", type=Path,
                        default=Path(os.environ.get("PET_RAW_ROOT", "data/raw")))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("results/deep_classification/convnext_tiny"))
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--require-cuda", action="store_true",
                        help="exit before training if PyTorch cannot use a CUDA GPU")
    parser.add_argument("--batch-size", type=int, choices=(16, 32), default=32,
                        help="shared classifier batch size; use 16 only by team agreement")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("workers cannot be negative")
    if args.require_cuda and choose_device().type != "cuda":
        parser.error("CUDA is unavailable. Use a CUDA-enabled PyTorch environment.")

    smoke = args.smoke or args.tuning_smoke
    folder = "smoke" if smoke else "winner_search" if args.tune else "initial_search"
    config = TrainingConfig(
        "convnext_tiny", args.output_root / folder, trial_id=folder,
        protocol=Protocol(epochs=1 if smoke else 12),
    )
    h = tuning_candidates(config.hyperparameters)[0] if args.tuning_smoke else config.hyperparameters
    config = replace(config, hyperparameters=replace(h, batch_size=2 if smoke else args.batch_size))

    def model_factory(trial):
        h = trial.hyperparameters
        return build_convnext_tiny(trial.protocol.num_classes, h.freeze_mode, h.dropout)

    def loader_factory(trial):
        p, h = trial.protocol, trial.hyperparameters
        limit = 4 if smoke else None
        train = PetClassificationDataset(
            "train", args.raw_root, args.manifest_dir,
            train_transform(p.input_size, h.augmentation_strength), limit,
        )
        val = PetClassificationDataset(
            "val", args.raw_root, args.manifest_dir, val_transform(p.input_size), limit,
        )
        return (
            make_loader(train, h.batch_size, True, p.seed, args.workers),
            make_loader(val, h.batch_size, False, p.seed, args.workers),
        )

    if args.grid or args.tune:
        search = run_winner_search if args.tune else run_initial_search
        result = search(model_factory, loader_factory, config)
        if result["winner"] is None:
            raise SystemExit(f"No trials completed. See {config.output_dir / 'search_results.csv'}")
        print("Winner:", result["winner"])
    else:
        seed_everything(config.protocol.seed)
        print(train_model(model_factory(config), *loader_factory(config), config))


if __name__ == "__main__":
    main()
