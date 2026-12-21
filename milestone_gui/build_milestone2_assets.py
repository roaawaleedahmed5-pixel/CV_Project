"""Bundle reviewed Milestone 2 evidence for the offline walkthrough."""

import csv
import json
import shutil
from pathlib import Path

from PIL import Image, ImageOps


GUI = Path(__file__).resolve().parent
ROOT = GUI.parent
RESULTS = ROOT / "results"
CLASSIFIERS = RESULTS / "deep_classification"
TUNING = CLASSIFIERS / "convnext_tiny/tune_20261221_141802"
ASSETS = GUI / "assets/m2"
RUNS = {
    "ResNet-50": CLASSIFIERS / "resnet50",
    "Swin-Tiny": CLASSIFIERS / "swin_tiny",
    "ConvNeXt-Tiny": CLASSIFIERS / "convnext_tiny/run_20261219_174025",
    "Tuned ConvNeXt": TUNING,
}


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def image(source, name, size):
    with Image.open(source) as original:
        thumbnail = ImageOps.exif_transpose(original).convert("RGB")
        thumbnail.thumbnail(size, Image.Resampling.LANCZOS)
        thumbnail.save(ASSETS / name, quality=88)
    return f"assets/m2/{name}"


def test_examples():
    models = {
        name: {row["image_id"]: row for row in rows(run / "official_test/predictions.csv")}
        for name, run in RUNS.items()
    }
    tuned = models["Tuned ConvNeXt"]
    initial = models["ConvNeXt-Tiny"]
    fixes = [key for key, row in tuned.items()
             if row["predicted_label"] == row["actual_label"]
             and initial[key]["predicted_label"] != row["actual_label"]]
    misses = [key for key, row in tuned.items() if row["predicted_label"] != row["actual_label"]]
    hits = [key for key, row in tuned.items()
            if all(item[key]["predicted_label"] == row["actual_label"] for item in models.values())]
    manifest = {row["image_id"]: row["image_relative_path"]
                for row in rows(ROOT / "data/manifests/test.csv")}
    examples = []
    for pool in (hits, fixes, misses):
        seen = set()
        for key in pool:
            row = tuned[key]
            label = row["actual_label"]
            if label in seen:
                continue
            seen.add(label)
            photo = ROOT / "data/raw" / manifest[key]
            examples.append({
                "id": key,
                "actual": row["actual_breed"],
                "image": image(photo, f"sample-{len(examples) + 1}.webp", (680, 560)),
                "predictions": {name: item[key]["predicted_breed"] for name, item in models.items()},
            })
            if len(seen) == 2:
                break
    return examples


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    semantic = rows(RESULTS / "semantic/table_2_2.csv")
    trial_rows = rows(TUNING / "winner_search/search_results.csv")
    assert len(trial_rows) == 12 and all(row["completion_status"] == "completed" for row in trial_rows)
    winner = read_json(TUNING / "winner_search/best_trial.json")
    assert winner["trial_id"] == "trial_04"
    shutil.copyfile(CLASSIFIERS / "table_2_1_test_confusions.svg", ASSETS / "classifier-confusions.svg")
    data = {
        "classifiers": rows(CLASSIFIERS / "table_2_1_classifiers.csv"),
        "tuned": read_json(TUNING / "official_test/summary.json"),
        "trials": trial_rows,
        "winner": winner["trial_id"],
        "examples": test_examples(),
        "semantic": [row for row in semantic if row["chosen"] == "True"],
        "semanticExamples": image(RESULTS / "semantic/predictions.png", "semantic-predictions.webp", (1450, 1100)),
        "semanticCurves": image(RESULTS / "semantic/learning_curves.png", "semantic-curves.webp", (1250, 800)),
    }
    assert len(data["classifiers"]) == 4 and len(data["semantic"]) == 2 and len(data["examples"]) == 6
    target = GUI / "milestone2-data.js"
    target.write_text("window.MILESTONE_TWO = " + json.dumps(data, indent=2) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
