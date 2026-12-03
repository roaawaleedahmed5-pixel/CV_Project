"""Export frozen Swin-Tiny features in the committed manifest row order."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision

from src.descriptors.backbone.backbone_descriptor import SwinBackbone
from src.data_loader import load_rgb


ROOT = Path(__file__).resolve().parents[3]
SPLIT_COUNTS = {"train": 2944, "val": 736, "test": 3669}
TIMING_FIELDS = ["split", "batch_index", "first_image_id", "last_image_id", "batch_size",
                 "preparation_seconds", "input_transfer_seconds", "inference_seconds",
                 "output_transfer_conversion_seconds", "total_seconds"]


def manifest_rows(manifest_dir: Path, split: str, *, smoke: bool = False) -> tuple[list[dict], list[str], np.ndarray]:
    if split not in SPLIT_COUNTS or (smoke and split != "train"):
        raise ValueError("Invalid split for this export")
    with (manifest_dir / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = SPLIT_COUNTS[split]
    saved_ids = (manifest_dir / f"{split}_ids.txt").read_text(encoding="utf-8").splitlines()
    mapping = json.loads((manifest_dir / "label_mapping.json").read_text(encoding="utf-8"))
    by_label = {int(item["label"]): item for item in mapping}
    ids = [row["image_id"] for row in rows]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    if (len(mapping) != 37 or sorted(by_label) != list(range(37))
            or len(rows) != expected or len(saved_ids) != expected or ids != saved_ids
            or len(set(ids)) != expected or not np.all((labels >= 0) & (labels <= 36))
            or any(row["split"] != split or int(row["official_class_id"]) - 1 != int(row["label"])
                   or row["image_relative_path"] != f"images/{row['image_id']}.jpg"
                   or row["breed_name"] != by_label[int(row["label"])]["breed_name"]
                   or int(row["official_class_id"]) != int(by_label[int(row["label"])]["official_class_id"])
                   for row in rows)):
        raise ValueError(f"Invalid or misaligned {split} manifest")
    if smoke:
        rows, ids, labels = rows[:4], ids[:4], labels[:4]
    return rows, ids, labels


def feature_dictionary(preparation: dict) -> list[dict]:
    return [{
        "index": index,
        "name": f"swin_t_embedding_{index:03d}",
        "method": "frozen ImageNet-pretrained Swin-Tiny",
        "computation": "Learned coordinate of the final normalised, spatially average-pooled and flattened backbone representation; no individual semantic meaning assigned",
        "preprocessing": preparation,
        "resolution": [224, 224],
    } for index in range(768)]


def validate_package(folder: Path, split: str, ids: list[str], labels: np.ndarray) -> dict:
    features = np.load(folder / f"{split}_features.npy", allow_pickle=False)
    saved_labels = np.load(folder / f"{split}_labels.npy", allow_pickle=False)
    saved_ids = np.load(folder / f"{split}_ids.npy", allow_pickle=False)
    if (features.shape != (len(ids), 768) or features.dtype != np.float32
            or saved_labels.shape != (len(ids),) or saved_labels.dtype != np.int64
            or saved_ids.dtype.kind != "U" or saved_ids.shape != (len(ids),)
            or saved_ids.tolist() != ids or not np.array_equal(saved_labels, labels)
            or not np.isfinite(features).all() or len(set(saved_ids.tolist())) != len(ids)):
        raise ValueError(f"Saved {split} feature package failed validation")
    return {"images": len(ids), "feature_shape": list(features.shape), "feature_dtype": str(features.dtype),
            "labels_dtype": str(saved_labels.dtype), "ids_dtype": str(saved_ids.dtype),
            "feature_array_bytes": int(features.nbytes), "manifest_alignment_checked": True,
            "all_finite": True, "unique_ids": True}


def save_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_features(raw_root: Path, manifest_dir: Path, output_dir: Path, *, batch_size: int = 4,
                    device: str = "cpu", smoke: bool = False, extractor: SwinBackbone | None = None) -> dict:
    """Export atomically; refuse to replace an existing package of any provenance."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not (raw_root / "images").is_dir() or not (raw_root / "annotations").is_dir():
        raise FileNotFoundError(f"Raw root must contain images/ and annotations/: {raw_root}")
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; refusing to mix or overwrite files: {output_dir}")
    splits = ("train",) if smoke else ("train", "val", "test")
    manifests = {split: manifest_rows(manifest_dir, split, smoke=smoke) for split in splits}
    all_ids = [image_id for _, ids, _ in manifests.values() for image_id in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Image IDs overlap across selected splits")
    extractor = extractor or SwinBackbone(device)
    if extractor.output_dim != 768:
        raise ValueError("Extractor must return 768 features")
    preparation = extractor.preparation_settings
    config = {
        "method": "frozen pretrained transformer embedding",
        "model": "torchvision.models.swin_t",
        "weights": "Swin_T_Weights.IMAGENET1K_V1",
        "extraction_point": "After final normalisation, spatial average pooling and flatten; classification head replaced by Identity",
        "output_dimension": 768, "preprocessing": preparation,
        "frozen": True, "evaluation_mode": True, "inference_mode": True,
        "device": str(extractor.device), "batch_size": batch_size, "dtype": "float32",
        "manifest_sources": [str(manifest_dir / f"{split}.csv") for split in splits],
        "splits": list(splits), "smoke": smoke,
        "smoke_warning": "TRAIN-only subset; do not use for model evaluation" if smoke else None,
        "feature_standardisation": None, "test_time_augmentation": False,
    }
    dictionary = feature_dictionary(preparation)
    if len(dictionary) != 768 or [item["index"] for item in dictionary] != list(range(768)):
        raise RuntimeError("Feature dictionary does not cover every embedding column")

    # Run a synthetic, untimed warm-up after model construction and before measuring any photographs.
    extractor.extract_batch([np.zeros((224, 224, 3), dtype=np.uint8)])
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="swin_t_224_", suffix=".partial", dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        timings: list[dict] = []
        summary_splits = {}
        for split in splits:
            rows, ids, labels = manifests[split]
            features = np.empty((len(rows), 768), dtype=np.float32)
            for start in range(0, len(rows), batch_size):
                chunk = rows[start:start + batch_size]
                images = [load_rgb(raw_root / row["image_relative_path"]) for row in chunk]
                values, times = extractor.extract_batch(images)
                if values.shape != (len(chunk), 768) or values.dtype != np.float32 or not np.isfinite(values).all():
                    raise ValueError(f"Invalid Swin features in {split} batch {start // batch_size}")
                features[start:start + len(chunk)] = values
                timings.append({"split": split, "batch_index": start // batch_size,
                                "first_image_id": ids[start], "last_image_id": ids[start + len(chunk) - 1],
                                "batch_size": len(chunk), **times})
                if (start + len(chunk)) % 100 == 0 or start + len(chunk) == len(rows):
                    print(f"{split}: {start + len(chunk)}/{len(rows)}", flush=True)
            np.save(stage / f"{split}_features.npy", features)
            np.save(stage / f"{split}_labels.npy", labels)
            np.save(stage / f"{split}_ids.npy", np.asarray(ids, dtype=np.str_))
            split_summary = validate_package(stage, split, ids, labels)
            split_rows = [row for row in timings if row["split"] == split]
            totals = {key: sum(float(row[key]) for row in split_rows) for key in TIMING_FIELDS[5:]}
            split_summary.update({"measured_batch_count": len(split_rows), "timing_totals_seconds": totals,
                                  "timing_average_ms_per_image_from_batches": {
                                      key: 1000 * value / len(rows) for key, value in totals.items()}})
            summary_splits[split] = split_summary

        with (stage / "timing.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=TIMING_FIELDS)
            writer.writeheader()
            writer.writerows(timings)
        save_json(stage / "config.json", config)
        save_json(stage / "feature_dictionary.json", dictionary)
        original = extractor.original_parameter_count
        classifier = extractor.classifier_parameter_count
        backbone = extractor.backbone_parameter_count
        if original - classifier != backbone or any(p.requires_grad for p in extractor.model.parameters()):
            raise RuntimeError("Model parameter counts or frozen state are inconsistent")
        overall_images = sum(item["images"] for item in summary_splits.values())
        overall_totals = {key: sum(item["timing_totals_seconds"][key] for item in summary_splits.values())
                          for key in TIMING_FIELDS[5:]}
        report = {
            "method": config["method"], "model": config["model"], "weights": config["weights"],
            "smoke": smoke, "splits": summary_splits,
            "overall": {"images": overall_images, "timing_totals_seconds": overall_totals,
                        "timing_average_ms_per_image_from_batches": {
                            key: 1000 * value / overall_images for key, value in overall_totals.items()}},
            "validation": {"manifest_order_and_labels": True, "no_duplicate_or_missing_ids": True,
                           "feature_shape_dtype_and_finiteness": True, "dictionary_columns": 768,
                           "zero_trainable_parameters": True},
            "software": {"python": platform.python_version(), "torch": torch.__version__,
                         "torchvision": torchvision.__version__, "numpy": np.__version__, "pillow": PIL.__version__},
            "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                         "logical_cpu_count": os.cpu_count(), "device": str(extractor.device),
                         "cuda_device_name": torch.cuda.get_device_name(extractor.device) if extractor.device.type == "cuda" else None},
            "parameter_counts": {"original_classifier_model": original, "removed_classifier": classifier,
                                 "head_removed_backbone": backbone, "trainable_after_freezing": 0},
            "backbone_parameter_bytes": sum(p.numel() * p.element_size() for p in extractor.model.parameters()),
            "feature_array_total_bytes": sum(item["feature_array_bytes"] for item in summary_splits.values()),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(extractor.device) if extractor.device.type == "cuda" else None,
            "cpu_peak_memory_bytes": None,
            "timing_boundary": "Batch timings begin after RGB image-file loading and end after output CPU NumPy conversion; preparation, input transfer, inference and output conversion are separate. Initial weight download, model construction, synthetic warm-up, file loading, validation and saving are excluded. Per-image averages divide measured batch totals by image count; individual image times were not measured.",
        }
        save_json(stage / "extraction_summary.json", report)
        # TemporaryDirectory cleans its old path after the completed package is moved.
        stage.rename(output_dir)
    print(f"Saved {output_dir}", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=None, help="Root containing images/ and annotations/")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Four TRAIN images to a separate, non-evaluation folder")
    args = parser.parse_args(argv)
    raw_root = (args.raw_root or Path(os.environ.get("PET_RAW_ROOT", ROOT / "data" / "raw"))).expanduser().resolve()
    name = "swin_t_224_smoke" if args.smoke else "swin_t_224"
    export_features(raw_root, ROOT / "data" / "manifests", ROOT / "features" / "backbone" / name,
                    batch_size=args.batch_size, device=args.device, smoke=args.smoke)


if __name__ == "__main__":
    main()
