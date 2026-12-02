"""Generate 128 × 128 handcrafted TEST blocks from the original photos."""

import argparse
import csv
from pathlib import Path

import numpy as np

from src.color_descriptor import color_descriptor
from src.data_loader import load_rgb
from src.hog_descriptor import hog_and_pooled
from src.preprocessing.baseline import baseline_preprocessing
from src.texture_descriptor import extract_glcm, extract_lbp


def extract(raw_root, record):
    image = baseline_preprocessing(load_rgb(raw_root / record["image_relative_path"]))
    hog, pooled = hog_and_pooled(image)
    return color_descriptor(image), extract_lbp(image), extract_glcm(image), hog, pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path, help="Directory containing the original images/ folder.")
    args = parser.parse_args()
    manifests = Path("data/manifests")
    paths = {
        "colour": "color/baseline_128", "lbp": "texture/baseline_128/lbp",
        "glcm": "texture/baseline_128/glcm", "hog": "hog/baseline_128",
        "pooled_hog": "pooled_hog/baseline_128",
    }
    with (manifests / "val.csv").open(encoding="utf-8", newline="") as stream:
        sample = list(csv.DictReader(stream))[:10]
    measured = list(zip(*(extract(args.raw_root, row) for row in sample)))
    for rows, path in zip(measured, paths.values()):
        expected = np.load(Path("features") / path / "val_features.npy", allow_pickle=False)[:len(sample)]
        np.testing.assert_allclose(rows, expected, rtol=1e-5, atol=1e-6, err_msg=path)
    print("All five extractors match the published baseline on 10 VAL photos.", flush=True)

    with (manifests / "test.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    ids = np.array([record["image_id"] for record in records])
    labels = np.array([int(record["label"]) for record in records], dtype=np.int64)
    matrices = [
        np.empty((len(records), len(rows[0])), dtype=np.float32) for rows in measured
    ]
    for index, record in enumerate(records):
        for matrix, vector in zip(matrices, extract(args.raw_root, record)):
            matrix[index] = vector
        if (index + 1) % 500 == 0:
            print(f"Extracted {index + 1} / {len(records)} TEST photos.", flush=True)
    output = Path("features/member5/baseline/test_blocks")
    for name, matrix in zip(paths, matrices):
        if not np.isfinite(matrix).all():
            raise ValueError(f"{name}: TEST features must be finite.")
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "test_features.npy", matrix, allow_pickle=False)
        np.save(folder / "test_ids.npy", ids, allow_pickle=False)
        np.save(folder / "test_labels.npy", labels, allow_pickle=False)
        print(f"{name}: {matrix.shape}")


if __name__ == "__main__":
    main()
