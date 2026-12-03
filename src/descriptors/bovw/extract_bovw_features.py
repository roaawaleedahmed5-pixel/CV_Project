"""Fit TRAIN-only BoVW vocabularies and export manifest-aligned feature packages.

Run from the repository root: python -m src.descriptors.bovw.extract_bovw_features [--smoke]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import PIL
import psutil

from src.descriptors.bovw.bovw_descriptor import (PREPARATION, SIFT_PARAMETERS, encode_histogram,
                                 extract_sift, fit_vocabulary, prepare_image, sample_descriptors)
from src.data_loader import load_rgb
from src.classifiers.evaluate_1nn import evaluate_1nn


ROOT = Path(__file__).resolve().parents[3]
COUNTS = {"train": 2944, "val": 736, "test": 3669}
VOCABULARIES = (100, 200, 500)
SEED = 42
PER_IMAGE_SAMPLE_LIMIT = 200
POOL_LIMIT = 30000
TIMING_FIELDS = ["split", "image_id", "descriptor_count", "preparation_seconds", "sift_seconds",
                 "assignment_seconds", "total_algorithm_seconds"]


def manifest_rows(manifest_dir: Path, split: str, *, smoke: bool = False):
    if split not in COUNTS:
        raise ValueError(f"Unknown split: {split}")
    with (manifest_dir / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["image_id"] for row in rows]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    saved_ids = (manifest_dir / f"{split}_ids.txt").read_text(encoding="utf-8").splitlines()
    mapping = json.loads((manifest_dir / "label_mapping.json").read_text(encoding="utf-8"))
    by_label = {int(item["label"]): item for item in mapping}
    if (len(rows) != COUNTS[split] or ids != saved_ids or len(set(ids)) != len(ids)
            or len(by_label) != 37 or sorted(by_label) != list(range(37))
            or any(row["split"] != split or row["image_relative_path"] != f"images/{row['image_id']}.jpg"
                   or int(row["official_class_id"]) - 1 != int(row["label"])
                   or not 0 <= int(row["label"]) < 37
                   or row["breed_name"] != by_label[int(row["label"])]["breed_name"] for row in rows)):
        raise ValueError(f"Invalid or misaligned {split} manifest")
    if smoke:
        rows, ids, labels = rows[:8], ids[:8], labels[:8]
    return rows, ids, labels


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def feature_dictionary(words: int) -> list[dict]:
    return [{"index": index, "name": f"bovw_word_{index:03d}",
             "method": "SIFT bag of visual words",
             "computation": (f"Proportion of this image's local SIFT descriptors assigned by Euclidean "
                             f"distance to centre row {index} in vocabulary.npy; zero when no descriptors"),
             "preprocessing": PREPARATION, "resolution": [224, 224]} for index in range(words)]


def validate_package(folder: Path, split: str, ids: list[str], labels: np.ndarray, words: int) -> dict:
    features = np.load(folder / f"{split}_features.npy", allow_pickle=False)
    saved_labels = np.load(folder / f"{split}_labels.npy", allow_pickle=False)
    saved_ids = np.load(folder / f"{split}_ids.npy", allow_pickle=False)
    centres = np.load(folder / "vocabulary.npy", allow_pickle=False)
    if (features.shape != (len(ids), words) or features.dtype != np.float32
            or labels.dtype != np.int64 or saved_labels.dtype != np.int64
            or saved_labels.shape != labels.shape or not np.array_equal(saved_labels, labels)
            or saved_ids.shape != (len(ids),) or saved_ids.dtype.kind != "U" or saved_ids.tolist() != ids
            or len(set(ids)) != len(ids) or centres.shape != (words, 128) or centres.dtype != np.float32
            or not np.isfinite(centres).all() or not np.isfinite(features).all()
            or np.any(features < 0) or not np.allclose(features.sum(axis=1)[features.sum(axis=1) > 0], 1, atol=1e-5)):
        raise ValueError(f"Invalid {split} BoVW package in {folder}")
    return {"images": len(ids), "feature_shape": list(features.shape), "feature_dtype": str(features.dtype),
            "zero_histogram_images": int(np.count_nonzero(features.sum(axis=1) == 0)),
            "feature_array_bytes": int(features.nbytes), "manifest_alignment_checked": True,
            "all_finite_nonnegative_and_l1_or_zero": True}


def _timed_sift(raw_root: Path, row: dict, sift):
    rgb = load_rgb(raw_root / row["image_relative_path"])
    start = time.perf_counter()
    gray = prepare_image(rgb)
    prepared_at = time.perf_counter()
    keypoints, descriptors = extract_sift(gray, sift)
    sift_at = time.perf_counter()
    return descriptors, len(keypoints), prepared_at - start, sift_at - prepared_at


def _save_split(stage_dirs: dict[int, Path], split: str, ids: list[str], labels: np.ndarray,
                matrices: dict[int, np.ndarray], centres: dict[int, np.ndarray]):
    summaries = {}
    for words, folder in stage_dirs.items():
        np.save(folder / f"{split}_features.npy", matrices[words])
        np.save(folder / f"{split}_labels.npy", labels)
        np.save(folder / f"{split}_ids.npy", np.asarray(ids, dtype=np.str_))
        summaries[words] = validate_package(folder, split, ids, labels, words)
    return summaries


def _encode_split(raw_root: Path, rows: list[dict], ids: list[str], labels: np.ndarray,
                  centres: dict[int, np.ndarray], stage_dirs: dict[int, Path], sift,
                  *, cached_train=None):
    matrices = {words: np.empty((len(rows), words), dtype=np.float32) for words in centres}
    timings = {words: [] for words in centres}
    counts = []
    for index, row in enumerate(rows):
        if cached_train is None:
            descriptors, count, prep_seconds, sift_seconds = _timed_sift(raw_root, row, sift)
        else:
            descriptors, count, prep_seconds, sift_seconds = cached_train[index]
        counts.append(count)
        for words, vocabulary in centres.items():
            start = time.perf_counter()
            matrices[words][index] = encode_histogram(descriptors, vocabulary)
            assignment_seconds = time.perf_counter() - start
            timings[words].append({"split": row["split"], "image_id": ids[index],
                                   "descriptor_count": count, "preparation_seconds": prep_seconds,
                                   "sift_seconds": sift_seconds, "assignment_seconds": assignment_seconds,
                                   "total_algorithm_seconds": prep_seconds + sift_seconds + assignment_seconds})
        if (index + 1) % 200 == 0 or index + 1 == len(rows):
            print(f"{row['split']}: {index + 1}/{len(rows)}", flush=True)
    summary = _save_split(stage_dirs, rows[0]["split"], ids, labels, matrices, centres)
    for words in centres:
        summary[words]["descriptor_count"] = {"min": min(counts), "max": max(counts),
                                              "mean": float(np.mean(counts)), "total": int(sum(counts))}
    return matrices, timings, summary


def _write_timing(folder: Path, rows: list[dict]) -> None:
    with (folder / "timing.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=TIMING_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _timing_totals(rows: list[dict]) -> dict:
    return {field: sum(row[field] for row in rows) for field in TIMING_FIELDS[3:]}


def _software_hardware() -> dict:
    return {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
            "pillow": PIL.__version__, "platform": platform.platform(), "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(), "physical_ram_bytes": psutil.virtual_memory().total,
            "process_rss_bytes_at_summary": psutil.Process().memory_info().rss,
            "process_peak_rss_bytes": None}


def export(raw_root: Path, manifest_dir: Path, output_root: Path, results_root: Path,
           *, smoke: bool = False, pool_limit: int = POOL_LIMIT) -> dict:
    """Make three fresh packages and select a vocabulary using VAL only."""
    if not (raw_root / "images").is_dir() or not (raw_root / "annotations").is_dir():
        raise FileNotFoundError(f"Raw root must contain images/ and annotations/: {raw_root}")
    if pool_limit < max(VOCABULARIES):
        raise ValueError("pool_limit must fit the largest vocabulary")
    destinations = {words: output_root / (f"vocab_{words}" + ("_smoke" if smoke else "")) for words in VOCABULARIES}
    if any(path.exists() for path in destinations.values()):
        raise FileExistsError("A destination already exists; refusing to mix or overwrite BoVW packages")
    if (results_root / "vocabulary_selection.csv").exists() and not smoke:
        raise FileExistsError("Vocabulary selection result already exists")
    manifests = {split: manifest_rows(manifest_dir, split, smoke=smoke) for split in ("train", "val")}
    all_ids = [image_id for _, ids, _ in manifests.values() for image_id in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("TRAIN and VAL image IDs overlap")
    rng = np.random.default_rng(SEED)
    sift = cv2.SIFT_create(**SIFT_PARAMETERS)
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bovw_", suffix=".partial", dir=output_root) as temporary:
        stage_dirs = {words: Path(temporary) / f"vocab_{words}" for words in VOCABULARIES}
        for folder in stage_dirs.values():
            folder.mkdir()
        cached_train = []
        sampled = []
        sampling_seconds = 0.0
        train_rows, train_ids, train_labels = manifests["train"]
        for index, row in enumerate(train_rows):
            descriptor, count, prep_seconds, sift_seconds = _timed_sift(raw_root, row, sift)
            cached_train.append((descriptor, count, prep_seconds, sift_seconds))
            sample_start = time.perf_counter()
            sample = sample_descriptors(descriptor, PER_IMAGE_SAMPLE_LIMIT, rng)
            sampling_seconds += time.perf_counter() - sample_start
            if len(sample):
                sampled.append(sample)
            if (index + 1) % 200 == 0 or index + 1 == len(train_rows):
                print(f"TRAIN SIFT sampling: {index + 1}/{len(train_rows)}", flush=True)
        pool = np.concatenate(sampled) if sampled else np.empty((0, 128), dtype=np.float32)
        per_image_pool_count = len(pool)
        if len(pool) > pool_limit:
            sample_start = time.perf_counter()
            pool = pool[rng.choice(len(pool), size=pool_limit, replace=False)]
            sampling_seconds += time.perf_counter() - sample_start
        pool = np.ascontiguousarray(pool, dtype=np.float32)
        if len(pool) < max(VOCABULARIES):
            raise ValueError("Insufficient TRAIN descriptors for all vocabularies")
        print(f"TRAIN fitting pool: {len(pool)} descriptors from {per_image_pool_count} per-image samples", flush=True)
        centres = {}
        fit_seconds = {}
        for words in VOCABULARIES:
            started = time.perf_counter()
            centres[words] = fit_vocabulary(pool, words, seed=SEED)
            fit_seconds[words] = time.perf_counter() - started
            np.save(stage_dirs[words] / "vocabulary.npy", centres[words])
            print(f"Fitted {words} words in {fit_seconds[words]:.2f}s", flush=True)
        split_matrices = {}
        split_timings = {}
        split_summaries = {}
        for split in ("train", "val"):
            rows, ids, labels = manifests[split]
            matrices, timings, summaries = _encode_split(raw_root, rows, ids, labels, centres, stage_dirs,
                                                           sift, cached_train=cached_train if split == "train" else None)
            split_matrices[split], split_timings[split], split_summaries[split] = matrices, timings, summaries
        del cached_train
        selection = []
        for words in VOCABULARIES:
            accuracy, _ = evaluate_1nn(split_matrices["train"][words], train_labels,
                                       split_matrices["val"][words], manifests["val"][2])
            rows = split_timings["train"][words] + split_timings["val"][words]
            totals = _timing_totals(rows)
            config = {"method": "SIFT bag of visual words", "preprocessing": PREPARATION,
                      "sift_parameters": SIFT_PARAMETERS, "opencv_version": cv2.__version__,
                      "vocabulary_size": words, "seed": SEED,
                      "sampling": {"per_train_image_limit": PER_IMAGE_SAMPLE_LIMIT, "global_pool_limit": pool_limit,
                                   "per_image_sampled_count": per_image_pool_count, "actual_fitting_count": len(pool),
                                   "sampled_from": "TRAIN only; labels unused"},
                      "kmeans": {"implementation": "cv2.kmeans", "initialisation": "KMEANS_PP_CENTERS",
                                 "attempts": 2, "max_iterations": 20, "epsilon": 0.1,
                                 "termination": "max iterations OR epsilon"},
                      "assignment_distance": "squared Euclidean; first index on exact ties",
                      "histogram_normalisation": "L1 proportions using all detected descriptors",
                      "zero_descriptor_policy": "all-zero histogram",
                      "manifest_sources": {split: str(manifest_dir / f"{split}.csv") for split in ("train", "val")},
                      "smoke": smoke, "output_dtype": "float32", "feature_standardisation": None}
            save_json(stage_dirs[words] / "config.json", config)
            dictionary = feature_dictionary(words)
            save_json(stage_dirs[words] / "feature_dictionary.json", dictionary)
            _write_timing(stage_dirs[words], rows)
            summary = {"method": config["method"], "vocabulary_size": words, "smoke": smoke,
                       "splits": {split: split_summaries[split][words] for split in ("train", "val")},
                       "validation": {"manifest_order_labels_and_ids": True,
                                      "centres_shape_dtype_and_finite": True,
                                      "feature_shape_dtype_nonnegative_finite_and_l1_or_zero": True,
                                      "dictionary_complete": len(dictionary) == words},
                       "fitting": {"sampled_per_image_total": per_image_pool_count,
                                   "actual_sample_count": len(pool), "sample_pool_bytes": int(pool.nbytes),
                                   "sampling_seconds": sampling_seconds,
                                   "fitting_seconds": fit_seconds[words], "vocabulary_bytes": int(centres[words].nbytes)},
                       "timing_totals_seconds": totals,
                       "timing_boundaries": "Preparation/SIFT start after image file loading; assignment ends after L1 histogram. TRAIN SIFT and preparation were performed during sampling then reused for encoding. Those shared costs appear in each package's timing.csv and must not be summed across vocabularies. K-means is separate. File loading, saving, validation and 1-NN evaluation excluded.",
                       "software_hardware": _software_hardware(), "val_1nn_accuracy": accuracy}
            save_json(stage_dirs[words] / "extraction_summary.json", summary)
            selection.append({"vocabulary_size": words, "fitting_descriptors": len(pool),
                              "vocabulary_fitting_seconds": fit_seconds[words], "feature_count": words,
                              "val_accuracy": accuracy, "extraction_seconds": totals["total_algorithm_seconds"]})
            print(f"VAL 1-NN: {words} words = {accuracy:.4%}", flush=True)
        selected = min(selection, key=lambda row: (-row["val_accuracy"], row["vocabulary_size"]))["vocabulary_size"]
        for words, destination in destinations.items():
            stage_dirs[words].rename(destination)
        if not smoke:
            results_root.mkdir(parents=True, exist_ok=True)
            with (results_root / "vocabulary_selection.csv").open("w", encoding="utf-8", newline="") as stream:
                fields = list(selection[0]) + ["selected"]
                writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows({**row, "selected": row["vocabulary_size"] == selected} for row in selection)
            encode_test(raw_root, manifest_dir, destinations[selected])
        return {"selected_vocabulary": selected, "selection": selection, "smoke": smoke}


def encode_test(raw_root: Path, manifest_dir: Path, folder: Path) -> dict:
    """Encode TEST with already saved centres; never refit or score TEST."""
    for suffix in ("features", "labels", "ids"):
        if (folder / f"test_{suffix}.npy").exists():
            raise FileExistsError("TEST output already exists; refusing to overwrite")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config["preprocessing"] != PREPARATION or config["sift_parameters"] != SIFT_PARAMETERS:
        raise ValueError("Saved vocabulary preparation or SIFT settings are incompatible")
    words = config["vocabulary_size"]
    centres = np.load(folder / "vocabulary.npy", allow_pickle=False)
    if centres.shape != (words, 128) or centres.dtype != np.float32 or not np.isfinite(centres).all():
        raise ValueError("Invalid saved vocabulary")
    rows, ids, labels = manifest_rows(manifest_dir, "test")
    sift = cv2.SIFT_create(**SIFT_PARAMETERS)
    matrices, timings, summaries = _encode_split(raw_root, rows, ids, labels, {words: centres}, {words: folder}, sift)
    del matrices
    with (folder / "timing.csv").open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=TIMING_FIELDS, lineterminator="\n")
        writer.writerows(timings[words])
    summary = json.loads((folder / "extraction_summary.json").read_text(encoding="utf-8"))
    summary["splits"]["test"] = summaries[words]
    summary["test_timing_totals_seconds"] = _timing_totals(timings[words])
    summary["test_policy"] = "Encoded using frozen VAL-selected vocabulary; no TEST classifier score or selection"
    save_json(folder / "extraction_summary.json", summary)
    config["manifest_sources"]["test"] = str(manifest_dir / "test.csv")
    save_json(folder / "config.json", config)
    return summaries[words]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, help="Directory containing images/ and annotations/")
    parser.add_argument("--smoke", action="store_true", help="Small separate TRAIN/VAL check; not for selection")
    parser.add_argument("--pool-limit", type=int, default=POOL_LIMIT)
    parser.add_argument("--encode-test", type=Path, help="Only encode TEST using a selected saved vocabulary folder")
    args = parser.parse_args(argv)
    raw_root = (args.raw_root or Path(os.environ.get("PET_RAW_ROOT", ROOT / "data" / "raw"))).expanduser().resolve()
    if args.encode_test:
        print(encode_test(raw_root, ROOT / "data" / "manifests", args.encode_test))
    else:
        print(export(raw_root, ROOT / "data" / "manifests", ROOT / "features" / "bovw",
                     ROOT / "results" / "bovw_descriptor", smoke=args.smoke, pool_limit=args.pool_limit))


if __name__ == "__main__":
    main()
