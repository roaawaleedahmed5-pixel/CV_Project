"""Export final C21 or C07 HOG and pooled-HOG packages from original photos.

Run from the repository root: python -m src.descriptors.hog.export_final_gradient --config C07
"""

import argparse
import csv
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import PIL

from src.data_loader import load_rgb
from src.descriptors.hog.extract_gradient_features import SETTINGS, feature_dictionary, feature_length, manifest_rows
from src.descriptors.hog.hog_descriptor import hog_and_pooled
from src.preprocessing.final import RECIPES, prepare_c07, prepare_c21


ROOT = Path(__file__).resolve().parents[3]
COUNTS = {"train": 2944, "val": 736, "test": 3669}
METHODS = ("hog", "pooled_hog")
TIMING_FIELDS = ("split", "image_id", "preprocessing_seconds", "hog_and_pooled_seconds", "combined_seconds")


def validate_saved(folder: Path, split: str, ids: list[str], labels: np.ndarray, width: int) -> dict:
    """Reopen a package and check every feature, ID and label against the manifest."""
    features = np.load(folder / f"{split}_features.npy", allow_pickle=False)
    saved_labels = np.load(folder / f"{split}_labels.npy", allow_pickle=False)
    saved_ids = np.load(folder / f"{split}_ids.npy", allow_pickle=False)
    if (features.shape != (len(ids), width) or features.dtype != np.float32
            or saved_labels.shape != labels.shape or saved_labels.dtype != np.int64
            or not np.array_equal(saved_labels, labels)
            or saved_ids.shape != (len(ids),) or saved_ids.dtype.kind != "U"
            or saved_ids.tolist() != ids or len(set(ids)) != len(ids)
            or not np.isfinite(features).all()):
        raise ValueError(f"Invalid or misaligned {split} gradient package in {folder}")
    return {"images": len(ids), "shape": list(features.shape), "feature_dtype": str(features.dtype),
            "labels_dtype": str(saved_labels.dtype), "ids_dtype": str(saved_ids.dtype),
            "feature_array_bytes": int(features.nbytes), "all_finite": True,
            "manifest_ids_and_labels_checked": True}


def _save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_final_gradient(raw_root: Path, feature_root: Path, *, config_id: str = "C21",
                          smoke: bool = False) -> dict:
    """Write two separate frozen-recipe packages; preserve existing destinations."""
    raw_root, feature_root = Path(raw_root), Path(feature_root)
    if config_id not in ("C21", "C07"):
        raise ValueError("config_id must be C21 or C07")
    recipe = RECIPES[config_id]
    expected_size = {"C21": 64, "C07": 96}[config_id]
    if recipe["resolution"] != [expected_size, expected_size]:
        raise ValueError(f"Frozen {config_id} recipe has changed")
    prepare = {"C21": prepare_c21, "C07": prepare_c07}[config_id]
    if not (raw_root / "images").is_dir() or not (raw_root / "annotations").is_dir():
        raise FileNotFoundError(f"Raw root must contain images/ and annotations/: {raw_root}")
    name = f"final_{config_id}" + ("_smoke" if smoke else "")
    destinations = {method: feature_root / method / name for method in METHODS}
    if any(path.exists() for path in destinations.values()):
        raise FileExistsError("A final gradient destination exists; refusing to overwrite it")
    manifests = {split: manifest_rows(split, limit=10 if smoke else None)
                 for split in (("train", "val") if smoke else COUNTS)}
    all_ids = [image_id for _, ids, _ in manifests.values() for image_id in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Gradient split IDs overlap")
    for split, (rows, ids, _) in manifests.items():
        if len(rows) != (10 if smoke else COUNTS[split]) or len(ids) != len(rows):
            raise ValueError(f"Wrong {split} manifest size")
    feature_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gradient-final-", dir=feature_root) as temporary:
        stage = {method: Path(temporary) / method for method in METHODS}
        for folder in stage.values():
            folder.mkdir()
        timings = []
        split_summaries = {method: {} for method in METHODS}
        width = {method: feature_length(expected_size, method) for method in METHODS}
        for split, (rows, ids, labels) in manifests.items():
            matrices = {method: np.empty((len(rows), width[method]), dtype=np.float32) for method in METHODS}
            first_timing = len(timings)
            for index, row in enumerate(rows):
                original = load_rgb(raw_root / row["image_relative_path"])
                start = time.perf_counter()
                prepared = prepare(original)
                after_preparation = time.perf_counter()
                hog, pooled = hog_and_pooled(prepared, **SETTINGS)
                after_descriptors = time.perf_counter()
                if prepared.shape != (expected_size, expected_size, 3) or prepared.dtype != np.uint8:
                    raise ValueError(f"Invalid {config_id} image: {ids[index]}")
                for method, vector in (("hog", hog), ("pooled_hog", pooled)):
                    if vector.shape != (width[method],) or vector.dtype != np.float32 or not np.isfinite(vector).all():
                        raise ValueError(f"Invalid {method} vector: {ids[index]}")
                    matrices[method][index] = vector
                timings.append({"split": split, "image_id": ids[index],
                                "preprocessing_seconds": after_preparation - start,
                                "hog_and_pooled_seconds": after_descriptors - after_preparation,
                                "combined_seconds": after_descriptors - start})
                if (index + 1) % 250 == 0 or index + 1 == len(rows):
                    print(f"{split}: {index + 1}/{len(rows)}", flush=True)
            split_timings = timings[first_timing:]
            totals = {field: sum(item[field] for item in split_timings) for field in TIMING_FIELDS[2:]}
            for method in METHODS:
                folder = stage[method]
                np.save(folder / f"{split}_features.npy", matrices[method])
                np.save(folder / f"{split}_labels.npy", labels)
                np.save(folder / f"{split}_ids.npy", np.asarray(ids, dtype=np.str_))
                split_summaries[method][split] = {**validate_saved(folder, split, ids, labels, width[method]),
                                                  "timing_totals_seconds_shared_run": totals,
                                                  "mean_combined_ms_per_image": 1000 * totals["combined_seconds"] / len(rows)}

        preprocessing = {**recipe, "input": "original RGB uint8 from src.data_loader.load_rgb",
                         "operation_order": ("bicubic stretch resize, then per-channel median filter"
                                             if config_id == "C21" else "bicubic stretch resize only"),
                         "median_padding": "NumPy reflect" if config_id == "C21" else None,
                         "intensity_normalisation": None}
        environment = {"python": platform.python_version(), "numpy": np.__version__, "pillow": PIL.__version__,
                       "platform": platform.platform(), "processor": platform.processor(),
                       "logical_cpu_count": os.cpu_count()}
        for method in METHODS:
            folder = stage[method]
            dictionary = feature_dictionary(expected_size, method)
            for entry in dictionary:
                entry["preprocessing"] = preprocessing
            if len(dictionary) != width[method] or [item["index"] for item in dictionary] != list(range(width[method])):
                raise ValueError("Gradient feature dictionary is incomplete")
            config = {"status": f"final {config_id} handcrafted gradient", "method": method,
                      "preprocessing": preprocessing, "descriptor": SETTINGS,
                      "feature_count": width[method], "splits": list(manifests), "smoke": smoke,
                      "timing_boundary": f"Starts after original image file loading; {config_id} preprocessing and shared HOG+pooled-HOG calculation; excludes file saving and validation. The two packages share one calculation; do not add their timings."}
            _save_json(folder / "config.json", config)
            _save_json(folder / "feature_dictionary.json", dictionary)
            _save_json(folder / "extraction_summary.json", {
                "config": config, "splits": split_summaries[method], "environment": environment,
                "validation": {"saved_feature_ids_labels_and_manifest_order": True,
                               "finite_shape_dtype_and_dictionary": True, "split_ids_disjoint": True}})
            with (folder / "timing.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=TIMING_FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(timings)
        for method, destination in destinations.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            stage[method].rename(destination)
            print(f"Saved {method}: {destination}", flush=True)
    return {method: split_summaries[method] for method in METHODS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, help="Root containing images/ and annotations/")
    parser.add_argument("--config", choices=("C21", "C07"), default="C21",
                        help="Frozen handcrafted recipe; default C21")
    parser.add_argument("--smoke", action="store_true", help="Separate ten-image TRAIN/VAL check")
    args = parser.parse_args(argv)
    raw_root = (args.raw_root or Path(os.environ.get("PET_RAW_ROOT", ROOT / "data" / "raw"))).expanduser().resolve()
    try:
        export_final_gradient(raw_root, ROOT / "features", config_id=args.config, smoke=args.smoke)
    except (OSError, ValueError) as error:
        parser.exit(status=1, message=f"{error}\n")


if __name__ == "__main__":
    main()
