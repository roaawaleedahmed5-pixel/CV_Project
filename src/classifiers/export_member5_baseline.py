"""Generate comparable 128 × 128 handcrafted blocks for every split."""

import argparse
import csv
from pathlib import Path
import json
import platform
import shutil
from time import perf_counter

import numpy as np

from src.descriptors.color.color_descriptor import color_descriptor
from src.data_loader import load_rgb
from src.descriptors.hog.hog_descriptor import hog_and_pooled
from src.preprocessing.baseline import baseline_preprocessing
from src.descriptors.texture.texture_descriptor import extract_glcm, extract_lbp

BLOCKS = {
    "colour": "color/baseline_128", "lbp": "texture/baseline_128/lbp",
    "glcm": "texture/baseline_128/glcm", "hog": "hog/baseline_128",
    "pooled_hog": "pooled_hog/baseline_128",
}
WIDTHS = (88, 50, 40, 8100, 36)
OUTPUT = Path("features/member5/baseline/regenerated")


def extract_split(raw_root, records):
    matrices = [np.empty((len(records), width), dtype=np.float32) for width in WIDTHS]
    preparation = 0.0
    extraction = np.zeros(len(BLOCKS))
    for index, record in enumerate(records):
        rgb = load_rgb(raw_root / record["image_relative_path"])
        start = perf_counter()
        image = baseline_preprocessing(rgb)
        preparation += perf_counter() - start
        for block, descriptor in enumerate((color_descriptor, extract_lbp, extract_glcm)):
            start = perf_counter()
            matrices[block][index] = descriptor(image)
            extraction[block] += perf_counter() - start
        start = perf_counter()
        matrices[3][index], matrices[4][index] = hog_and_pooled(image)
        extraction[3] += perf_counter() - start
        if (index + 1) % 500 == 0:
            print(f"Extracted {index + 1} / {len(records)} photos.", flush=True)
    extraction[4] = extraction[3]
    return matrices, 1000 * (preparation + extraction) / len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path, help="Directory containing the original images/ folder.")
    args = parser.parse_args()
    summaries = {path: {} for path in BLOCKS.values()}
    for split in ("train", "val", "test"):
        print(f"Extracting {split.upper()} with the 128 × 128 recipe.", flush=True)
        with Path(f"data/manifests/{split}.csv").open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        ids = np.array([record["image_id"] for record in records])
        labels = np.array([int(record["label"]) for record in records], dtype=np.int64)
        matrices, timings = extract_split(args.raw_root, records)
        for (name, path), matrix, milliseconds in zip(BLOCKS.items(), matrices, timings):
            if not np.isfinite(matrix).all():
                raise ValueError(f"{name}: {split} features must be finite.")
            folder = OUTPUT / path
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / f"{split}_features.npy", matrix, allow_pickle=False)
            np.save(folder / f"{split}_ids.npy", ids, allow_pickle=False)
            np.save(folder / f"{split}_labels.npy", labels, allow_pickle=False)
            differences = None
            if split != "test":
                reference = np.load(Path("features") / path / f"{split}_features.npy", allow_pickle=False)
                differences = int(np.count_nonzero(
                    ~np.isclose(matrix, reference, rtol=1e-5, atol=1e-6).all(axis=1)
                ))
            summaries[path][split] = {
                "mean_ms_per_image": float(milliseconds), "matrix_bytes": matrix.nbytes,
                "rows_different_from_published_cache": differences,
            }
            print(f"{name}: {matrix.shape}, differing cached rows: {differences}", flush=True)
    for name, path in BLOCKS.items():
        folder = OUTPUT / path
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path("features") / path / "feature_dictionary.json", folder / "feature_dictionary.json")
        timing = "Shared resize plus descriptor; excludes image loading, saving and checks."
        if name in ("hog", "pooled_hog"):
            timing += " HOG and pooled HOG share one extraction time."
        summary = {"regenerated": True, "processor": platform.processor(),
                   "timing_boundary": timing, "splits": summaries[path]}
        (folder / "extraction_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
