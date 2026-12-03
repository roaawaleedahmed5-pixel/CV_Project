"""Extract separate HOG and pooled-HOG baseline packages from saved manifests.

Run from the repository root: python -m src.descriptors.hog.extract_gradient_features [--smoke]
"""

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import PIL

from src.data_loader import load_rgb
from src.descriptors.hog.hog_descriptor import cell_histograms, gradient_components, normalized_blocks
from src.preprocessing.baseline import baseline_preprocessing


ROOT = Path(__file__).resolve().parents[3]
SETTINGS = {"cell_size": 8, "bins": 9, "block_size": 2, "block_stride": 1, "epsilon": 1e-6}


def feature_length(size, method):
    cells = size // SETTINGS["cell_size"]
    blocks = (cells - SETTINGS["block_size"]) // SETTINGS["block_stride"] + 1
    return (blocks * blocks if method == "hog" else 1) * SETTINGS["block_size"] ** 2 * SETTINGS["bins"]


def feature_dictionary(size, method):
    prep = {"resolution": [size, size], "interpolation": "bicubic", "aspect_ratio_policy": "stretch",
            "filter": None, "contrast": None, "intensity_normalisation": None}
    cells = size // SETTINGS["cell_size"]
    blocks = (cells - SETTINGS["block_size"]) // SETTINGS["block_stride"] + 1
    entries = []
    locations = ((r, c) for r in range(blocks) for c in range(blocks)) if method == "hog" else ((None, None),)
    for br, bc in locations:
        for cr in range(SETTINGS["block_size"]):
            for cc in range(SETTINGS["block_size"]):
                for bin_index in range(SETTINGS["bins"]):
                    angle = bin_index * 180 / SETTINGS["bins"]
                    location = f"block_{br:02d}_{bc:02d}_" if method == "hog" else "all_blocks_mean_"
                    computation = (
                        f"L2-normalised block entry, within-block cell ({cr},{cc}), "
                        f"unsigned orientation bin {bin_index} centred at {angle:g} degrees"
                    )
                    if method == "pooled_hog":
                        computation += "; arithmetic mean of this entry across every spatial block location"
                    entries.append({"index": len(entries), "name": f"{location}cell_{cr}_{cc}_bin_{bin_index:02d}",
                                    "method": method, "computation": computation,
                                    "preprocessing": prep, "resolution": [size, size]})
    assert len(entries) == feature_length(size, method)
    return entries


def manifest_rows(split, limit=None):
    with (ROOT / "data" / "manifests" / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if limit is not None:
        rows = rows[:limit]
    ids = [row["image_id"] for row in rows]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    saved_ids = (ROOT / "data" / "manifests" / f"{split}_ids.txt").read_text(encoding="utf-8").splitlines()
    if (not rows or len(ids) != len(set(ids)) or ids != saved_ids[:len(ids)]
            or not np.all((labels >= 0) & (labels < 37))
            or any(int(row["official_class_id"]) - 1 != int(row["label"]) or row["split"] != split for row in rows)):
        raise ValueError(f"Invalid or misaligned {split} manifest")
    return rows, ids, labels


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=None, help="Directory containing images/ and annotations/")
    parser.add_argument("--size", type=int, choices=(64, 96, 128), default=128)
    parser.add_argument("--smoke", action="store_true", help="Process 10 TRAIN and 10 VAL images into separate smoke folders")
    args = parser.parse_args(argv)
    raw_root = (args.raw_root or Path(os.environ.get("PET_RAW_ROOT", ROOT / "data" / "raw"))).expanduser().resolve()
    if not (raw_root / "images").is_dir() or not (raw_root / "annotations").is_dir():
        parser.error(f"Raw root must contain images/ and annotations/: {raw_root}")

    folder_name = f"baseline_{args.size}" + ("_smoke" if args.smoke else "")
    outputs = {method: ROOT / "features" / method / folder_name for method in ("hog", "pooled_hog")}
    for folder in outputs.values():
        folder.mkdir(parents=True, exist_ok=True)
    config = {
        "status": "development baseline", "size": [args.size, args.size], "preprocessing": {
            "input": "RGB uint8 from src.data_loader.load_rgb", "interpolation": "bicubic",
            "aspect_ratio_policy": "stretch", "filter": None, "contrast": None, "intensity_normalisation": None},
        "descriptor": {**SETTINGS, "grayscale": "0.299 R + 0.587 G + 0.114 B; retain input numeric scale",
            "derivative": "central difference / 2 inside; one-sided difference at edges",
            "orientations": "unsigned [0,180) degrees; magnitude votes linearly between circular bin centres",
            "spatial_voting": "one cell per pixel, no spatial interpolation",
            "block_normalisation": "v / sqrt(sum(v^2) + epsilon^2)",
            "flatten_order": "block row, block column, cell row, cell column, orientation bin",
            "pooling": "mean corresponding entries of normalised blocks over all block rows and columns"},
        "smoke": args.smoke, "split_source": "committed data/manifests; row order preserved",
    }
    report = {"config": config, "python": platform.python_version(), "numpy": np.__version__,
              "pillow": PIL.__version__, "platform": platform.platform(), "processor": platform.processor(),
              "cpu_count": os.cpu_count(), "machine": platform.machine(),
              "timing_boundary": "image loading excluded; separately time bicubic resize, common gradients/histograms/blocks, and each vector; file saving excluded",
              "timing_note": "Both packages share one run. Standalone method costs are estimates from common time plus that method's vector step; do not add them together."}
    timings = []
    for split in ("train", "val"):
        rows, ids, labels = manifest_rows(split, limit=10 if args.smoke else None)
        matrices = {method: np.empty((len(rows), feature_length(args.size, method)), dtype=np.float32)
                    for method in outputs}
        for index, row in enumerate(rows):
            rgb = load_rgb(raw_root / row["image_relative_path"])
            start = time.perf_counter()
            prepared = baseline_preprocessing(rgb, size=args.size)
            after_resize = time.perf_counter()
            _, _, _, magnitude, angle = gradient_components(prepared)
            hist = cell_histograms(magnitude, angle, SETTINGS["cell_size"], SETTINGS["bins"])
            blocks = normalized_blocks(hist, SETTINGS["block_size"], SETTINGS["block_stride"], SETTINGS["epsilon"])
            after_shared = time.perf_counter()
            hog = np.asarray(blocks.ravel(), dtype=np.float32)
            after_hog = time.perf_counter()
            pooled = np.asarray(blocks.mean(axis=(0, 1)).ravel(), dtype=np.float32)
            after_descriptor = time.perf_counter()
            for method, vector in (("hog", hog), ("pooled_hog", pooled)):
                if vector.shape != (matrices[method].shape[1],) or vector.dtype != np.float32 or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid {method} vector: {ids[index]}")
                matrices[method][index] = vector
            timings.append({"split": split, "image_id": ids[index],
                            "resize_seconds": after_resize - start,
                            "shared_gradient_histogram_block_seconds": after_shared - after_resize,
                            "hog_vector_seconds": after_hog - after_shared,
                            "pooled_vector_seconds": after_descriptor - after_hog,
                            "hog_standalone_estimate_seconds": after_hog - start,
                            "pooled_standalone_estimate_seconds": (after_shared - start) + (after_descriptor - after_hog),
                            "combined_seconds": after_descriptor - start})
            if (index + 1) % 250 == 0 or index + 1 == len(rows):
                print(f"{split}: {index + 1}/{len(rows)}", flush=True)
        for method, folder in outputs.items():
            X = matrices[method]
            ids_array = np.asarray(ids, dtype=np.str_)
            np.save(folder / f"{split}_features.npy", X)
            np.save(folder / f"{split}_labels.npy", labels)
            np.save(folder / f"{split}_ids.npy", ids_array)
            # Reopen without pickle and check each row against the manifest.
            loaded_x = np.load(folder / f"{split}_features.npy", allow_pickle=False)
            loaded_y = np.load(folder / f"{split}_labels.npy", allow_pickle=False)
            loaded_ids = np.load(folder / f"{split}_ids.npy", allow_pickle=False)
            if (not np.array_equal(loaded_x, X) or not np.array_equal(loaded_y, labels)
                    or loaded_ids.tolist() != ids or not np.isfinite(loaded_x).all()):
                raise ValueError(f"Saved {method} {split} package failed validation")
            split_times = [item for item in timings if item["split"] == split]
            total = sum(item["combined_seconds"] for item in split_times)
            own_key = "hog_standalone_estimate_seconds" if method == "hog" else "pooled_standalone_estimate_seconds"
            own_total = sum(item[own_key] for item in split_times)
            report.setdefault("splits", {}).setdefault(method, {})[split] = {
                "shape": list(X.shape), "dtype": str(X.dtype), "labels_dtype": str(labels.dtype),
                "ids_dtype": str(ids_array.dtype), "matrix_bytes": X.nbytes,
                "total_resize_plus_shared_descriptor_seconds": total,
                "mean_resize_plus_shared_descriptor_ms_per_image": 1000 * total / len(rows),
                "total_resize_plus_method_estimate_seconds": own_total,
                "mean_resize_plus_method_estimate_ms_per_image": 1000 * own_total / len(rows),
                "total_resize_seconds": sum(item["resize_seconds"] for item in split_times),
                "total_shared_gradient_histogram_block_seconds": sum(item["shared_gradient_histogram_block_seconds"] for item in split_times),
                "total_hog_vector_seconds": sum(item["hog_vector_seconds"] for item in split_times),
                "total_pooled_vector_seconds": sum(item["pooled_vector_seconds"] for item in split_times),
                "all_finite": True, "manifest_alignment_checked": True}

    for method, folder in outputs.items():
        method_config = {**config, "method": method, "feature_count": feature_length(args.size, method)}
        save_json(folder / "config.json", method_config)
        save_json(folder / "feature_dictionary.json", feature_dictionary(args.size, method))
        save_json(folder / "extraction_summary.json", {**report, "method": method, "splits": report["splits"][method]})
        with (folder / "timing.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(timings[0]))
            writer.writeheader()
            writer.writerows(timings)
        print(f"Saved {method}: {folder}")


if __name__ == "__main__":
    main()
