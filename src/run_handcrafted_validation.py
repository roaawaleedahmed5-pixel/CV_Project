"""Assemble handcrafted caches and score 1-NN and K-NN on VAL."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.evaluate_1nn import load_feature_split
from src.evaluate_knn import validation_grid


def assemble(recipe, features, manifests, output, test_sources=None):
    folder = {"c21": "final_C21", "baseline": "baseline_128"}[recipe]
    folders = {
        "colour": features / "color" / folder,
        "lbp": features / "texture" / folder / "lbp",
        "glcm": features / "texture" / folder / "glcm",
        "hog": features / "hog" / folder,
        "pooled_hog": features / "pooled_hog" / folder,
    }
    splits = ("train", "val", "test") if recipe == "c21" or test_sources else ("train", "val")
    combined = {}
    separate = {name: {} for name in folders}
    dictionary = []

    for split in splits:
        matrices = []
        for name, path in folders.items():
            source = test_sources[name] if split == "test" and test_sources else path
            matrix, labels, ids = load_feature_split(source, manifests, split)
            if matrix.dtype != np.float32 or not np.isfinite(matrix).all():
                raise ValueError(f"{path}/{split}: expected finite float32 features.")
            entries = json.loads((path / "feature_dictionary.json").read_text(encoding="utf-8"))
            if [entry["index"] for entry in entries] != list(range(matrix.shape[1])):
                raise ValueError(f"{path}/{split}: feature dictionary must match columns.")
            if split == "train":
                offset = len(dictionary)
                dictionary.extend(
                    dict(entry, index=offset + entry["index"], source_block=name)
                    for entry in entries
                )
            if split != "test":
                separate[name][split] = (matrix, labels)
            matrices.append(matrix)
        combined[split] = (np.concatenate(matrices, axis=1), labels, ids)

    output.mkdir(parents=True, exist_ok=True)
    for split, (matrix, labels, ids) in combined.items():
        np.save(output / f"{split}_features.npy", matrix, allow_pickle=False)
        np.save(output / f"{split}_labels.npy", labels, allow_pickle=False)
        np.save(output / f"{split}_ids.npy", np.asarray(ids), allow_pickle=False)
    (output / "feature_dictionary.json").write_text(
        json.dumps(dictionary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    separate["all_handcrafted"] = {
        split: combined[split][:2] for split in ("train", "val")
    }
    return separate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=("c21", "baseline"))
    args = parser.parse_args()
    features = Path("features")
    recipe = args.recipe
    output = features / "member5" / recipe
    feature_sets = assemble(recipe, features, Path("data/manifests"), output)
    results = Path("results") / f"member5_{recipe}_val_grid.csv"
    fields = ("feature_set", "features", "distance", "k", "correct", "total",
              "val_accuracy", "chosen_knn")
    with results.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for name, splits in feature_sets.items():
            train, labels = splits["train"]
            val, expected = splits["val"]
            trials = list(validation_grid(train, labels, val, expected))
            # On a VAL accuracy tie, prefer smaller K, then Euclidean.
            winner = max(
                (trial for trial in trials if trial[1] != 1),
                key=lambda trial: (trial[2], -trial[1], trial[0] == "euclidean"),
            )
            for distance, k, accuracy, predictions in trials:
                writer.writerow({
                    "feature_set": name, "features": train.shape[1], "distance": distance,
                    "k": k, "correct": np.count_nonzero(predictions == expected),
                    "total": len(expected), "val_accuracy": f"{accuracy:.10f}",
                    "chosen_knn": (distance, k) == winner[:2],
                })
            print(f"{name}: 1-NN {trials[0][2]:.2%}; K-NN {winner[2]:.2%} "
                  f"({winner[0]}, K={winner[1]})")
    print(f"Saved combined matrices to {output} and VAL grid to {results}.")


if __name__ == "__main__":
    main()
