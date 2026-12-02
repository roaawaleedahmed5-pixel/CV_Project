"""Evaluate feature matrices with TRAIN-standardised Euclidean 1-NN."""

import argparse
import csv
from pathlib import Path

import numpy as np


def standardize_splits(X_train, y_train, X_val, y_val):
    """Validate and standardise both matrices using TRAIN statistics."""
    train = np.asarray(X_train, dtype=np.float64)
    val = np.asarray(X_val, dtype=np.float64)
    train_labels = np.asarray(y_train)
    val_labels = np.asarray(y_val)

    if train.ndim != 2 or val.ndim != 2 or not train.size or not val.size:
        raise ValueError("TRAIN and VAL features must be nonempty matrices.")
    if train.shape[1] != val.shape[1]:
        raise ValueError("TRAIN and VAL must have the same feature columns.")
    if train_labels.shape != (len(train),) or val_labels.shape != (len(val),):
        raise ValueError("Each feature row must have exactly one label.")
    if not np.isfinite(train).all() or not np.isfinite(val).all():
        raise ValueError("Features must be finite.")

    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    # Identify constant columns directly, even when rounding affects std.
    scale[(scale == 0) | np.all(train == train[0], axis=0)] = 1
    train = (train - mean) / scale
    val = (val - mean) / scale
    return train, train_labels, val, val_labels


def evaluate_1nn(X_train, y_train, X_val, y_val):
    """Return (accuracy as a fraction, predictions in VAL row order)."""
    train, train_labels, val, val_labels = standardize_splits(
        X_train, y_train, X_val, y_val
    )

    predictions = np.empty(len(val), dtype=train_labels.dtype)
    for index, query in enumerate(val):
        # Square root preserves distance order. argmin picks the first TRAIN
        # row when distances are equal.
        differences = train - query
        distances_squared = np.einsum("ij,ij->i", differences, differences)
        predictions[index] = train_labels[np.argmin(distances_squared)]

    return float(np.mean(predictions == val_labels)), predictions


def load_feature_split(feature_dir, manifest_dir, split):
    features = np.load(feature_dir / f"{split}_features.npy", allow_pickle=False)
    labels = np.load(feature_dir / f"{split}_labels.npy", allow_pickle=False)
    ids_path = feature_dir / f"{split}_ids.npy"
    if ids_path.is_file():
        ids = np.load(ids_path, allow_pickle=False).tolist()
    else:
        ids = (feature_dir / f"{split}_ids.txt").read_text(encoding="utf-8").splitlines()
    with (manifest_dir / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    if ids != [row["image_id"] for row in rows]:
        raise ValueError(f"{split}: feature IDs do not match the manifest order.")
    if labels.dtype.kind not in "iu" or not np.array_equal(
        labels, [int(row["label"]) for row in rows]
    ):
        raise ValueError(f"{split}: feature labels do not match the manifest.")
    if features.ndim != 2 or len(features) != len(ids):
        raise ValueError(f"{split}: expected one feature row per image ID.")
    return features, labels, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature_dir", type=Path)
    parser.add_argument("--manifests", type=Path, default=Path("data/manifests"))
    parser.add_argument("--predictions", type=Path, help="Optional output CSV.")
    args = parser.parse_args()

    X_train, y_train, _ = load_feature_split(args.feature_dir, args.manifests, "train")
    X_val, y_val, ids = load_feature_split(args.feature_dir, args.manifests, "val")
    accuracy, predictions = evaluate_1nn(X_train, y_train, X_val, y_val)
    correct = np.count_nonzero(predictions == y_val)
    print(f"VAL accuracy: {accuracy:.4%} ({correct}/{len(y_val)} correct)")
    print(f"Features per image: {X_val.shape[1]}")

    if args.predictions is not None:
        with args.predictions.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["image_id", "label", "prediction"])
            writer.writerows(zip(ids, y_val, predictions))


if __name__ == "__main__":
    main()
