"""Package a local, browser-only Milestone 1 demonstration from verified caches."""

import csv
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_rgb
from src.classifiers.evaluate_1nn import load_feature_split, standardize_splits
from src.classifiers.evaluate_knn import evaluate_knn
from src.preprocessing.experiment_configs import CONFIGS, prepare
from src.preprocessing.final import prepare_c21

OUT = ROOT / "milestone_gui"
ASSETS = OUT / "assets"
MANIFESTS = ROOT / "data/manifests"
RAW = ROOT / "data/raw"
RESULTS = ROOT / "results/member5_final/c21"
BASELINE = "2c36d3e"
BLOCKS = {
    "colour": "color/final_C21",
    "lbp": "texture/final_C21/lbp",
    "glcm": "texture/final_C21/glcm",
    "hog": "hog/final_C21",
    "pooled_hog": "pooled_hog/final_C21",
    "backbone": "backbone/swin_t_224",
    "bovw": "bovw/vocab_100",
}


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def baseline_csv(name):
    contents = subprocess.check_output(
        ["git", "show", f"{BASELINE}:results/member5_final/baseline/{name}"],
        cwd=ROOT, encoding="utf-8",
    )
    return list(csv.DictReader(contents.splitlines()))


def jpg(image, name, dimensions, focus=(0.5, 0.5)):
    image = ImageOps.fit(image.convert("RGB"), dimensions, centering=focus)
    image.save(ASSETS / f"{name}.jpg", quality=90, optimize=True)
    return f"assets/{name}.jpg"


def photo(record):
    path = RAW / record["image_relative_path"]
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def rgb_histogram(pixels):
    domain = (-3, 3) if pixels.dtype.kind == "f" else (0, 256)
    return [
        np.histogram(channel, bins=24, range=domain)[0].tolist()
        for channel in np.moveaxis(pixels, -1, 0)
    ]


def main():
    ASSETS.mkdir(exist_ok=True)
    mapping = json.loads((MANIFESTS / "label_mapping.json").read_text(encoding="utf-8"))
    names = [row["breed_name"].replace("_", " ").title() for row in mapping]
    train_rows = rows(MANIFESTS / "train.csv")
    test_rows = rows(MANIFESTS / "test.csv")
    packages = {}
    for name, folder in BLOCKS.items():
        packages[name] = ROOT / "features" / folder
    train, y, _ = load_feature_split(packages["backbone"], MANIFESTS, "train")
    test, labels, ids = load_feature_split(packages["backbone"], MANIFESTS, "test")
    accuracy, predictions = evaluate_knn(train, y, test, labels, 5, "cosine")
    assert np.count_nonzero(predictions == labels) == 3323
    rng = np.random.default_rng(42)
    sample_indices = np.concatenate([
        rng.choice(np.flatnonzero(predictions == labels), 6, replace=False),
        rng.choice(np.flatnonzero(predictions != labels), 6, replace=False),
    ])
    scaled_train, _, scaled_test, _ = standardize_splits(train, y, test[sample_indices], labels[sample_indices])
    unit_train = scaled_train / np.linalg.norm(scaled_train, axis=1, keepdims=True)
    unit_test = scaled_test / np.linalg.norm(scaled_test, axis=1, keepdims=True)
    similarities = np.clip(unit_test @ unit_train.T, -1, 1)
    nearest = np.argsort(-similarities, axis=1, kind="stable")[:, :5]
    gallery = []
    for sample, index in enumerate(sample_indices):
        record = test_rows[index]
        image = jpg(photo(record), f"test-{sample}", (530, 400))
        differences = scaled_train - scaled_test[sample]
        square_distances = np.einsum("ij,ij->i", differences, differences)
        euclidean_nearest = int(np.argmin(square_distances))
        gallery.append({
            "id": ids[index], "image": image, "actual": names[labels[index]],
            "prediction": names[predictions[index]], "correct": bool(labels[index] == predictions[index]),
            "one": {
                "prediction": names[y[euclidean_nearest]],
                "correct": bool(labels[index] == y[euclidean_nearest]),
                "neighbours": [{
                    "id": train_rows[euclidean_nearest]["image_id"],
                    "breed": names[y[euclidean_nearest]],
                    "distance": float(np.sqrt(square_distances[euclidean_nearest])),
                }],
            },
            "neighbours": [
                {"id": train_rows[neighbour]["image_id"], "breed": names[y[neighbour]],
                 "similarity": float(similarities[sample, neighbour])}
                for neighbour in nearest[sample]
            ],
        })
    photo_records = {row["image_id"]: row for row in (*train_rows, *test_rows)}
    hero_beagle = jpg(photo(photo_records["beagle_10"]), "hero-beagle", (800, 720), (0.52, 0.43))
    hero_cat = jpg(photo(photo_records["Bombay_125"]), "hero-bombay", (490, 620))
    prep_sample = photo_records["Bombay_125"]
    original = load_rgb(RAW / prep_sample["image_relative_path"])
    preparations = {"raw": {"image": jpg(Image.fromarray(original), "prep-raw", (500, 500)),
                             "histogram": rgb_histogram(original)}}
    prepared = {key: prepare(original, config) for key, config in CONFIGS.items()}
    prepared["C21"] = prepare_c21(original)
    for key, pixels in prepared.items():
        display = pixels if pixels.dtype.kind != "f" else ((np.clip(pixels, -3, 3) + 3) * 42.5).astype(np.uint8)
        image = Image.fromarray(display).resize((500, 500), Image.Resampling.NEAREST)
        image.save(ASSETS / f"prep-{key.lower()}.jpg", quality=91)
        preparations[key] = {"image": f"assets/prep-{key.lower()}.jpg", "histogram": rgb_histogram(pixels)}
    examples = {}
    for method, package in packages.items():
        matrix, _, training_ids = load_feature_split(package, MANIFESTS, "train")
        value = matrix[training_ids.index("Bombay_125")]
        dictionary = json.loads((package / "feature_dictionary.json").read_text(encoding="utf-8"))
        examples[method] = [
            {"label": item["name"], "value": float(number)}
            for item, number in zip(dictionary[:12], value[:12])
        ]
    figures = {
        "colour": "color_descriptor/breed_color_histograms.png",
        "lbp": "texture/final_C21_examples.png", "glcm": "texture/final_C21_glcm_directional_comparison.png",
        "hog": "gradient_descriptor/hog_walkthrough.png", "pooled_hog": "gradient_descriptor/hog_pooling_location_example.png",
        "backbone": "backbone_descriptor/swin_architecture.png", "bovw": "bovw_descriptor/bovw_keypoints.png",
        "test_confusion": "member5_final/c21/test_knn_confusion.png",
        "val_confusion": "member5_final/c21/val_knn_confusion.png",
    }
    for name, path in figures.items():
        with Image.open(ROOT / "results" / path) as picture:
            picture.thumbnail((1400, 1000))
            picture.save(ASSETS / f"{name}.webp", quality=88)
    for split in ("val", "test"):
        path = f"results/member5_final/baseline/{split}_knn_confusion.png"
        payload = subprocess.check_output(["git", "show", f"{BASELINE}:{path}"], cwd=ROOT)
        name = f"{split}_baseline_confusion"
        with Image.open(BytesIO(payload)) as picture:
            picture.thumbnail((1400, 1000))
            picture.save(ASSETS / f"{name}.webp", quality=88)
        figures[name] = path
    data = {
        "hero": [hero_beagle, hero_cat], "accuracy": accuracy, "gallery": gallery,
        "splits": [{"name": split, "count": len(rows(MANIFESTS / f"{split}.csv"))}
                   for split in ("train", "val", "test")],
        "breeds": names, "preparations": preparations,
        "preprocessing": rows(ROOT / "results/preprocessing/final_study/table_1_1_preprocessing.csv"),
        "featureExamples": examples,
        "figures": {name: f"assets/{name}.webp" for name in figures},
        "results": {
            recipe: {key: reader(filename) for key, filename in (
                ("sets", "table_1_2_feature_sets.csv"), ("grid", "table_1_3_knn_grid.csv"),
                ("mrmr", "table_1_4_mrmr.csv"), ("cost", "val_classifier_cost.csv"),
                ("extraction", "val_extraction_cost.csv"),
            )}
            for recipe, reader in (
                ("c21", lambda name: rows(RESULTS / name)), ("baseline", baseline_csv),
            )
        },
    }
    (OUT / "data.js").write_text(
        "window.MILESTONE_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"Packaged {len(gallery)} TEST photos and both evaluation branches in {OUT}")


if __name__ == "__main__":
    main()
