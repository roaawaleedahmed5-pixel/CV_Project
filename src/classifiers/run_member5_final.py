"""Run Milestone 1 feature comparisons, mRMR and frozen TEST evaluation."""

import argparse
from collections import Counter
import csv
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from src.classifiers.evaluate_1nn import load_feature_split
from src.classifiers.evaluate_knn import DISTANCES, NEIGHBOUR_COUNTS, evaluate_knn, validation_grid
from src.classifiers.run_handcrafted_validation import assemble


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def methods(recipe, cache, include_test, baseline_cache=None):
    root = Path("features")
    handcrafted_root = baseline_cache if baseline_cache is not None else root
    folder = {"c21": "final_C21", "baseline": "baseline_128"}[recipe]
    paths = {
        "colour": handcrafted_root / "color" / folder,
        "lbp": handcrafted_root / "texture" / folder / "lbp",
        "glcm": handcrafted_root / "texture" / folder / "glcm",
        "hog": handcrafted_root / "hog" / folder,
        "pooled_hog": handcrafted_root / "pooled_hog" / folder,
        "all_handcrafted": cache / "handcrafted",
        "backbone": root / "backbone" / "swin_t_224",
        "bovw": root / "bovw" / "vocab_100",
    }
    handcrafted = assemble(
        recipe, handcrafted_root, Path("data/manifests"), cache / "handcrafted",
        include_baseline_test=include_test and recipe == "baseline",
    )
    for name in ("backbone", "bovw"):
        handcrafted[name] = {
            split: load_feature_split(paths[name], Path("data/manifests"), split)[:2]
            for split in ("train", "val")
        }
    return handcrafted, paths


def combine_all(feature_sets, paths, cache, include_test):
    names = ("all_handcrafted", "backbone", "bovw")
    dictionary = []
    for name in names:
        entries = json.loads((paths[name] / "feature_dictionary.json").read_text(encoding="utf-8"))
        train = feature_sets[name]["train"][0]
        if [entry["index"] for entry in entries] != list(range(train.shape[1])):
            raise ValueError(f"Dictionary does not match {name} feature columns.")
        offset = len(dictionary)
        dictionary.extend(
            dict(entry, index=offset + entry["index"],
                 source_block=entry.get("source_block", name))
            for entry in entries
        )
    all_splits = {}
    splits = ("train", "val", "test") if include_test else ("train", "val")
    for split in splits:
        blocks = [
            load_feature_split(paths[name], Path("data/manifests"), split) for name in names
        ]
        matrix = np.concatenate([block[0] for block in blocks], axis=1)
        if matrix.dtype != np.float32 or matrix.shape[1] != len(dictionary) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid ALL matrix for {split}.")
        _, labels, ids = blocks[0]
        np.save(cache / f"{split}_features.npy", matrix, allow_pickle=False)
        np.save(cache / f"{split}_labels.npy", labels, allow_pickle=False)
        np.save(cache / f"{split}_ids.npy", np.asarray(ids), allow_pickle=False)
        all_splits[split] = matrix, labels
    write_json(cache / "feature_dictionary.json", dictionary)
    return all_splits, dictionary


def measure(predictions, labels):
    confusion = np.zeros((37, 37), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * confusion.diagonal(), denominator, out=np.zeros(37), where=denominator != 0)
    return float(np.mean(predictions == labels)), float(f1.mean()), confusion


def record_score(results, name, split, distance, k, matrix, predictions, labels):
    accuracy, f1, confusion = measure(predictions, labels)
    np.savetxt(results / "confusion" / f"{name}_{split}_{k}nn.csv", confusion, fmt="%d", delimiter=",")
    return {
        "feature_set": name, "split": split, "features": matrix.shape[1],
        "k": k, "distance": distance, "accuracy": accuracy, "macro_f1": f1,
        "correct": int(np.count_nonzero(predictions == labels)), "total": len(labels),
    }


def timed_prediction(train, y_train, query, labels, k, distance):
    start = perf_counter()
    accuracy, predictions = evaluate_knn(train, y_train, query, labels, k, distance)
    return accuracy, predictions, (perf_counter() - start) * 1000 / len(query)


def extraction_costs(paths, feature_sets):
    for name in ("colour", "lbp", "glcm", "hog", "pooled_hog", "backbone", "bovw"):
        folder = paths[name]
        summary = folder / "extraction_summary.json"
        meta = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {}
        val = meta.get("splits", meta).get("val", {})
        hardware = meta.get("hardware", meta.get("environment", meta.get("software_hardware", meta)))
        source = summary
        if meta.get("regenerated"):
            milliseconds = val["mean_ms_per_image"]
            boundary = meta["timing_boundary"]
        elif name in ("lbp", "glcm", "bovw"):
            source = folder / "timing.csv"
            with source.open(encoding="utf-8", newline="") as stream:
                rows = [row for row in csv.DictReader(stream) if row["split"] == "val"]
            if name == "bovw":
                milliseconds = 1000 * sum(float(row["total_algorithm_seconds"]) for row in rows) / len(rows)
                boundary = "Image preparation, SIFT and histogram assignment."
            else:
                milliseconds = float(rows[0]["mean_preprocessing_and_descriptor_ms"])
                boundary = "Preprocessing plus this descriptor. LBP and GLCM share preprocessing."
                config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
                hardware = config.get("environment", hardware)
        elif name == "backbone":
            milliseconds = val["timing_average_ms_per_image_from_batches"]["total_seconds"]
            boundary = "Image preparation, model execution, input and output transfers."
        elif name in ("hog", "pooled_hog"):
            if "mean_combined_ms_per_image" in val:
                milliseconds = val["mean_combined_ms_per_image"]
                boundary = "Shared HOG and pooled HOG extraction. Count this timing once."
            else:
                milliseconds = val["mean_resize_plus_method_estimate_ms_per_image"]
                boundary = "Estimated standalone extraction. Shared HOG work overlaps."
        else:
            milliseconds = val["mean_ms_per_image"]
            boundary = val["timing_boundary"]
        yield {
            "feature_set": name, "val_extraction_ms_per_image": milliseconds,
            "train_feature_bytes": feature_sets[name]["train"][0].nbytes,
            "val_feature_bytes": feature_sets[name]["val"][0].nbytes,
            "processor": hardware.get("processor", ""),
            "timing_boundary": boundary, "source": source.as_posix(),
        }


def validation_figures(results, feature_sets, grid, subsets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 3, figsize=(11, 9), layout="constrained")
    for axis, name in zip(axes.flat, feature_sets):
        for distance in DISTANCES:
            rows = [row for row in grid if row["feature_set"] == name
                    and row["distance"] == distance and row["k"] != 1]
            axis.plot([row["k"] for row in rows],
                      [100 * row["val_accuracy"] for row in rows], "o-", label=distance)
        axis.set(title=name.replace("_", " "), xticks=NEIGHBOUR_COUNTS,
                 xlabel="Neighbours", ylabel="VAL accuracy (%)")
    axes.flat[0].legend()
    figure.savefig(results / "val_accuracy_by_k.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    counts = [row["selected_features"] for row in subsets]
    axis.plot(counts, [100 * row["val_accuracy"] for row in subsets], "o-")
    axis.set(xticks=counts, xlabel="Selected feature count", ylabel="VAL accuracy (%)")
    figure.savefig(results / "val_mrmr_accuracy.png", dpi=160)
    plt.close(figure)


def confusion_figure(results, split, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 3, figsize=(11, 10), layout="constrained")
    for axis, row in zip(axes.flat, (item for item in scores if item["k"] != 1)):
        name = row["feature_set"]
        path = results / "confusion" / f"{name}_{split}_{row['k']}nn.csv"
        matrix = np.loadtxt(path, delimiter=",")
        axis.imshow(matrix, cmap="Blues", interpolation="nearest")
        axis.set(title=name.replace("_", " "), xlabel="Predicted breed ID", ylabel="True breed ID")
    figure.savefig(results / f"{split}_knn_confusion.png", dpi=160)
    plt.close(figure)


def select_mrmr(train, labels, dictionary):
    import pandas as pd
    from mrmr import mrmr_classif
    from mrmr.pandas import f_classif

    # Reject constant TRAIN columns. Correlations use centred unit-length
    # columns so a matrix-vector product gives Pearson correlations.
    active = np.flatnonzero(np.ptp(train, axis=0) != 0)
    frame = pd.DataFrame(train[:, active], columns=active)
    centered = np.array(frame, dtype=np.float64, order="F", copy=True)
    centered -= centered.mean(axis=0)
    centered /= np.linalg.norm(centered, axis=0)
    positions = {int(column): index for index, column in enumerate(active)}
    target = pd.Series(labels)
    start = perf_counter()
    relevance = f_classif(frame, target, n_jobs=1)
    relevance_seconds = perf_counter() - start

    def pearson(target_column, features, **_):
        columns = [positions[column] for column in features]
        correlations = centered.T @ centered[:, positions[target_column]]
        return pd.Series(np.clip(correlations[columns], -1, 1), index=features)

    ranked = {}
    for count in (20, 50, 100):
        start = perf_counter()
        indices = mrmr_classif(
            frame, target, K=count, relevance=lambda **_: relevance, redundancy=pearson,
            denominator="mean", n_jobs=1, show_progress=False,
        )
        elapsed = relevance_seconds + perf_counter() - start
        if len(indices) != count:
            raise ValueError(f"mRMR returned {len(indices)} columns for requested {count}.")
        indices = [int(index) for index in indices]
        origins = Counter(dictionary[index]["source_block"] for index in indices)
        ranked[count] = (indices, elapsed, dict(origins))
        print(f"mRMR {count}: {elapsed:.2f} s", flush=True)
    return ranked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=("c21", "baseline"))
    parser.add_argument("--test", action="store_true", help="Score TEST using saved VAL choices.")
    parser.add_argument("--baseline-cache", type=Path, help="Root of the regenerated baseline blocks.")
    args = parser.parse_args()
    if args.recipe == "c21" and args.baseline_cache is not None:
        parser.error("--baseline-cache applies only to the baseline recipe.")
    if args.recipe == "baseline" and args.test and args.baseline_cache is None:
        parser.error("Baseline TEST requires regenerated blocks for all splits. Pass --baseline-cache.")
    cache = Path("features/member5") / args.recipe
    results = Path("results/member5_final") / args.recipe
    frozen = results / "val_choices.json"
    baseline_cache = args.baseline_cache.as_posix() if args.baseline_cache is not None else None
    if args.test:
        choices = json.loads(frozen.read_text(encoding="utf-8"))
        if choices.get("baseline_cache") != baseline_cache:
            parser.error("TEST must use the same feature source as the saved VAL run.")
    (results / "confusion").mkdir(parents=True, exist_ok=True)
    all_path = cache / "all"
    all_path.mkdir(parents=True, exist_ok=True)
    feature_sets, paths = methods(args.recipe, cache, args.test, args.baseline_cache)
    feature_sets["all"], dictionary = combine_all(feature_sets, paths, all_path, args.test)
    paths["all"] = all_path
    feature_hashes = {}
    for split in ("train", "val"):
        with (all_path / f"{split}_features.npy").open("rb") as stream:
            feature_hashes[split] = file_digest(stream, "sha256").hexdigest()

    if args.test:
        if choices.get("feature_hashes", feature_hashes) != feature_hashes:
            raise ValueError("TRAIN/VAL features differ from the frozen validation run.")
        test_scores, subset_scores = [], []
        for name, splits in feature_sets.items():
            train, y_train = splits["train"]
            test, labels, _ = load_feature_split(paths[name], Path("data/manifests"), "test")
            for distance, k in (("euclidean", 1), tuple(choices["knn"][name])):
                _, predictions, ms = timed_prediction(train, y_train, test, labels, k, distance)
                record = record_score(results, name, "test", distance, k, test, predictions, labels)
                test_scores.append(dict(record, evaluation_ms_per_image=ms))
        train, y_train = feature_sets["all"]["train"]
        test, labels = feature_sets["all"]["test"]
        distance, k = choices["knn"]["all"]
        for count, indices in choices["mrmr_columns"].items():
            accuracy, _, ms = timed_prediction(train[:, indices], y_train, test[:, indices], labels, k, distance)
            subset_scores.append({"selected_features": int(count), "test_accuracy": accuracy,
                                  "evaluation_ms_per_image": ms})
        write_csv(results / "test_feature_sets.csv", test_scores)
        write_csv(results / "test_mrmr.csv", subset_scores)
        confusion_figure(results, "test", test_scores)
        return

    choices = {"knn": {}, "mrmr_columns": {}, "baseline_cache": baseline_cache,
               "feature_hashes": feature_hashes}
    grid_rows, scores, costs = [], [], []
    for name, splits in feature_sets.items():
        train, y_train = splits["train"]
        val, labels = splits["val"]
        trials = list(validation_grid(train, y_train, val, labels))
        winner = max((row for row in trials if row[1] != 1), key=lambda row: (row[2], -row[1], row[0] == "euclidean"))
        choices["knn"][name] = winner[:2]
        for distance, k, accuracy, predictions in trials:
            grid_rows.append({"feature_set": name, "features": train.shape[1], "distance": distance,
                              "k": k, "val_accuracy": accuracy, "chosen_knn": (distance, k) == winner[:2]})
            if k == 1 or (distance, k) == winner[:2]:
                scores.append(record_score(results, name, "val", distance, k, val, predictions, labels))
        for k in NEIGHBOUR_COUNTS:
            for distance in DISTANCES:
                _, _, ms = timed_prediction(train, y_train, val, labels, k, distance)
                costs.append({"feature_set": name, "k": k, "distance": distance,
                              "train_feature_bytes": train.nbytes, "val_feature_bytes": val.nbytes,
                              "evaluation_ms_per_image": ms})
        print(f"{name}: VAL {winner[2]:.4%} ({winner[0]}, K={winner[1]})", flush=True)
    write_csv(results / "val_grid.csv", grid_rows)
    write_csv(results / "val_feature_sets.csv", scores)
    write_csv(results / "val_classifier_cost.csv", costs)
    write_csv(results / "val_extraction_cost.csv", list(extraction_costs(paths, feature_sets)))

    train, y_train = feature_sets["all"]["train"]
    val, labels = feature_sets["all"]["val"]
    distance, k = choices["knn"]["all"]
    start = perf_counter()
    ranked = select_mrmr(train, y_train, dictionary)
    selection_wall_seconds = perf_counter() - start
    subset_scores = []
    for count, (indices, elapsed, origins) in ranked.items():
        choices["mrmr_columns"][count] = indices
        accuracy, _, ms = timed_prediction(train[:, indices], y_train, val[:, indices], labels, k, distance)
        subset_scores.append({"selected_features": count, "val_accuracy": accuracy,
                              "selection_seconds": elapsed, "source_counts": json.dumps(origins, sort_keys=True),
                              "evaluation_ms_per_image": ms})
    winner = max(subset_scores, key=lambda row: (row["val_accuracy"], -row["selected_features"]))
    choices["mrmr_k"] = winner["selected_features"]
    write_csv(results / "val_mrmr.csv", subset_scores)
    write_json(results / "protocol.json", {
        "mrmr_package": "mrmr-selection", "mrmr_version": version("mrmr-selection"),
        "relevance": "ANOVA F statistic", "redundancy": "mean absolute Pearson correlation",
        "formulation": "relevance divided by redundancy", "selection_wall_seconds": selection_wall_seconds,
        "timing_boundary": "Classifier timings include scaling, distances, ranking and voting; exclude I/O.",
        "platform": platform.platform(), "processor": platform.processor(), "numpy": np.__version__,
    })
    write_json(frozen, choices)
    validation_figures(results, feature_sets, grid_rows, subset_scores)
    confusion_figure(results, "val", scores)


if __name__ == "__main__":
    main()
