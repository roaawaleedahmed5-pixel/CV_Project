"""Score validation-selected Milestone 2 classifiers on the official TEST split."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loader import load_rgb
from src.deep_classification.models.convnext_tiny import build_convnext_tiny
from src.deep_classification.models.resnet50 import build_resnet50
from src.deep_classification.models.swin_tiny import build_swin_tiny
from src.deep_classification.shared.transforms import val_transform


RESULTS = Path("results/deep_classification")
SELECTIONS = {
    "initial": ("convnext_tiny/run_20261219_174025", "initial_search", "trial_02"),
    "tuned": ("convnext_tiny/tune_20261221_141802", "winner_search", "trial_04"),
    "resnet50": ("resnet50", "initial_search", "trial_03"),
    "swin_tiny": ("swin_tiny", "initial_search", "trial_01"),
}
BUILDERS = {"convnext_tiny": build_convnext_tiny, "resnet50": build_resnet50,
            "swin_tiny": build_swin_tiny}


class OfficialTest(Dataset):
    def __init__(self, manifests, raw_root):
        self.raw_root = raw_root
        self.transform = val_transform(224)
        with (manifests / "test.csv").open(encoding="utf-8", newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        ids = [row["image_id"] for row in self.rows]
        expected = (manifests / "test_ids.txt").read_text(encoding="utf-8").splitlines()
        if len(set(ids)) != 3669 or ids != expected:
            raise ValueError("TEST manifest does not match the 3,669 official TEST IDs")
        for split in ("train", "val"):
            other = set((manifests / f"{split}_ids.txt").read_text(encoding="utf-8").splitlines())
            if other.intersection(ids):
                raise ValueError(f"Official TEST overlaps {split.upper()}")
        mapping = json.loads((manifests / "label_mapping.json").read_text(encoding="utf-8"))
        labels = {int(record["label"]): record["breed_name"] for record in mapping}
        self.breeds = [labels[i] for i in range(37)]
        for row in self.rows:
            image_path = raw_root / row["image_relative_path"]
            label = int(row["label"])
            if (row["official_split"] != "test" or row["split"] != "test"
                    or labels.get(label) != row["breed_name"]
                    or int(row["official_class_id"]) != label + 1):
                raise ValueError(f"Invalid TEST label or split for {row['image_id']}")
            if not image_path.is_file():
                raise FileNotFoundError(image_path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.fromarray(load_rgb(self.raw_root / row["image_relative_path"]))
        return self.transform(image), int(row["label"])


def load_selected(run, search, trial, model_name, supplied=None):
    selection = json.loads((run / search / "best_trial.json").read_text())
    trial_summary = json.loads((run / search / trial / "summary.json").read_text())
    checkpoint = supplied or run / search / trial / "best_model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"VAL-selected {model_name} {trial} checkpoint is missing: {checkpoint}")
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    verification = {
        "convnext_tiny": "checkpoint_val.json",
        "resnet50": "best_checkpoint_verification.json",
    }.get(model_name)
    if verification:
        verified = json.loads((run / "verification" / verification).read_text())
        if digest != verified["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash differs from the verified file: {checkpoint}")
    if (selection["trial_id"] != trial or trial_summary["completion_status"] != "completed"
            or trial_summary["best_val_accuracy"] != selection["best_val_accuracy"]):
        raise ValueError(f"Checkpoint does not match the recorded VAL selection: {checkpoint}")

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = json.loads(json.dumps(saved["config"]))
    expected = selection["config"]
    fields = ("model_name", "trial_id", "protocol", "hyperparameters")
    if (saved["model_name"] != model_name or saved["num_classes"] != 37
            or any(config[field] != expected[field] for field in fields)
            or saved["best_val_accuracy"] != selection["best_val_accuracy"]
            or saved["best_epoch"] != trial_summary["best_epoch"]
            or saved["freeze_mode"] != expected["hyperparameters"]["freeze_mode"]
            or saved["dropout"] != expected["hyperparameters"]["dropout"]):
        raise ValueError(f"Unexpected checkpoint metadata: {checkpoint}")
    model = BUILDERS[model_name](37, saved["freeze_mode"], saved["dropout"], pretrained=False)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval(), checkpoint, digest, saved, trial_summary["training_duration_seconds"]


def evaluate(model, loader, name):
    actual, predicted = [], []
    inference_seconds = 0.0
    start = perf_counter()
    with torch.inference_mode():
        for index, (images, labels) in enumerate(loader, 1):
            tick = perf_counter()
            logits = model(images)
            inference_seconds += perf_counter() - tick
            if logits.shape != (len(labels), 37) or not torch.isfinite(logits).all():
                raise ValueError("Expected 37 finite classification logits per image")
            actual.extend(labels.tolist())
            predicted.extend(logits.argmax(1).tolist())
            if index % 16 == 0 or index == len(loader):
                print(f"{name}: {len(actual)}/{len(loader.dataset)} TEST images", flush=True)
    return actual, predicted, inference_seconds, perf_counter() - start


def save_results(output, dataset, actual, predicted, metadata):
    counts = np.zeros((37, 37), dtype=int)
    np.add.at(counts, (actual, predicted), 1)
    diagonal = counts.diagonal()
    support = counts.sum(axis=1) + counts.sum(axis=0)
    f1 = np.divide(2 * diagonal, support, out=np.zeros(37), where=support != 0)
    samples = len(dataset)
    if len(actual) != samples or len(predicted) != samples or counts.sum() != samples:
        raise ValueError("Missing TEST predictions")
    summary = {
        **metadata, "split": "test", "samples": samples,
        "correct": int(diagonal.sum()), "accuracy": float(diagonal.sum() / samples),
        "macro_f1": float(f1.mean()),
        "forward_ms_per_image": 1000 * metadata["forward_seconds"] / samples,
    }
    staging = output.with_name(f".{output.name}.{uuid4().hex}.part")
    staging.mkdir()
    try:
        with (staging / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image_id", "actual_label", "predicted_label", "actual_breed", "predicted_breed"))
            writer.writerows((row["image_id"], a, b, dataset.breeds[a], dataset.breeds[b])
                             for row, a, b in zip(dataset.rows, actual, predicted))
        with (staging / "confusion.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["actual/predicted", *dataset.breeds])
            writer.writerows([breed, *row] for breed, row in zip(dataset.breeds, counts))
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    finally:
        if staging.exists():
            for file in staging.iterdir():
                file.unlink()
            staging.rmdir()
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path(os.environ.get("PET_RAW_ROOT", "data/raw")))
    parser.add_argument("--model", choices=(*SELECTIONS, "both"), default="both")
    parser.add_argument("--checkpoint", type=Path, help="path to the selected checkpoint for one model")
    args = parser.parse_args()
    if args.model == "both" and args.checkpoint:
        parser.error("--checkpoint requires one --model")
    torch.set_num_threads(4)
    dataset = OfficialTest(Path("data/manifests"), args.raw_root)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)
    names = ("initial", "tuned") if args.model == "both" else (args.model,)
    jobs = []
    for name in names:
        folder, search, trial = SELECTIONS[name]
        run = RESULTS / folder
        output = run / "official_test"
        if output.exists():
            raise FileExistsError(f"Official TEST results already exist: {output}")
        model_name = "convnext_tiny" if name in {"initial", "tuned"} else name
        jobs.append((name, trial, output, load_selected(run, search, trial, model_name, args.checkpoint)))
    print(f"Verified checkpoint selections and {len(dataset)} TEST files.", flush=True)
    for name, trial, output, (model, checkpoint, digest, saved, training_seconds) in jobs:
        actual, predicted, forward, elapsed = evaluate(model, loader, name)
        save_results(output, dataset, actual, predicted, {
            "model": saved["model_name"], "stage": "tuned" if name == "tuned" else "initial",
            "trial_id": trial, "training_duration_seconds": training_seconds,
            "best_epoch": saved["best_epoch"], "val_accuracy": saved["best_val_accuracy"],
            "checkpoint": checkpoint.as_posix(), "checkpoint_sha256": digest,
            "checkpoint_bytes": checkpoint.stat().st_size,
            "parameters": sum(p.numel() for p in model.parameters()),
            "device": "cpu", "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
            "precision": "float32", "batch_size": loader.batch_size, "threads": torch.get_num_threads(),
            "torch": torch.__version__, "forward_seconds": forward, "evaluation_seconds": elapsed,
            "timing_boundary": "CPU forward only. Excludes input loading, preprocessing, argmax and metrics.",
        })


if __name__ == "__main__":
    main()
