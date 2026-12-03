"""Combine saved validation and TEST results into Milestone 1 report tables."""

import argparse
import csv
from pathlib import Path

from src.classifiers.run_member5_final import write_csv


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=("c21", "baseline"))
    args = parser.parse_args()
    root = Path("results/member5_final") / args.recipe
    validation = read_rows(root / "val_feature_sets.csv")
    test = {
        (row["feature_set"], row["distance"], row["k"]): row
        for row in read_rows(root / "test_feature_sets.csv")
    }
    comparison = []
    for row in validation:
        key = row["feature_set"], row["distance"], row["k"]
        final = test[key]
        comparison.append({
            "feature_set": key[0], "features": row["features"],
            "classifier": "1-NN" if key[2] == "1" else "K-NN",
            "distance": key[1], "k": key[2],
            "val_accuracy": row["accuracy"], "val_macro_f1": row["macro_f1"],
            "test_accuracy": final["accuracy"], "test_macro_f1": final["macro_f1"],
        })
    write_csv(root / "table_1_2_feature_sets.csv", comparison)

    grid = []
    for row in read_rows(root / "val_grid.csv"):
        if row["k"] == "1":
            continue
        key = row["feature_set"], row["distance"], row["k"]
        row["test_accuracy"] = test[key]["accuracy"] if row["chosen_knn"] == "True" else ""
        grid.append(row)
    write_csv(root / "table_1_3_knn_grid.csv", grid)

    subset_test = {
        row["selected_features"]: row["test_accuracy"]
        for row in read_rows(root / "test_mrmr.csv")
    }
    subsets = read_rows(root / "val_mrmr.csv")
    for row in subsets:
        row["test_accuracy"] = subset_test[row["selected_features"]]
    write_csv(root / "table_1_4_mrmr.csv", subsets)


if __name__ == "__main__":
    main()
