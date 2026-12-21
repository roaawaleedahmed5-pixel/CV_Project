"""Read the repository's frozen TEST predictions or build them from Member 2's PNGs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
from PIL import Image

from .data import MANIFEST, OUT, digest, rows, save

NAME = "test_predictions.npz"


def read_predictions(root, ids, checkpoint):
    path = root / NAME
    meta = json.loads((root/"test_predictions.json").read_text(encoding="utf-8"))
    if digest(path) != meta["sha256"]:
        raise ValueError("Prediction file checksum mismatch")
    with np.load(path, allow_pickle=False) as saved:
        if saved["image_ids"].tolist() != ids or saved["checkpoint_sha256"].item() != checkpoint:
            raise ValueError("Unexpected TEST order or checkpoint")
        labels = saved["labels"]
    if (labels.dtype != np.uint8 or labels.shape != (len(ids), 256, 256)
            or labels.max() > 2):
        raise ValueError("Invalid predicted labels")
    return labels


def build(root, ids, checkpoint):
    for sub in ("pet_masks", "trimaps"):
        if {p.stem for p in (root/sub).glob("*.png")} != set(ids):
            raise ValueError(f"Unexpected IDs in {sub}")

    def load_one(key):
        with Image.open(root/"trimaps"/f"{key}.png") as f:
            mask = np.array(f)
        with Image.open(root/"pet_masks"/f"{key}.png") as f:
            if not np.array_equal(np.asarray(f), (mask == 0)*255):
                raise ValueError(f"Pet mask mismatch for {key}")
        return mask

    with ThreadPoolExecutor(6) as pool:
        labels = np.stack(list(pool.map(load_one, ids)))
    path = root / NAME
    np.savez_compressed(path, labels=labels, image_ids=np.array(ids),
                        checkpoint_sha256=np.array(checkpoint))
    save(root/"test_predictions.json", dict(sha256=digest(path), count=len(ids),
        split="test", checkpoint_sha256=checkpoint,
        classes=["pet", "background", "border"], shape=list(labels.shape)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Member 2 only, requires both local PNG folders")
    args = parser.parse_args()
    keys = [r["image_id"] for r in rows("test")]
    test = json.loads((OUT/"test.json").read_text())
    checkpoint = json.loads((OUT/"selected.json").read_text())["sha256"]
    if checkpoint != test["checkpoint_sha256"] or digest(MANIFEST/"test_ids.txt") != test["test_ids_sha256"]:
        raise ValueError("TEST provenance mismatch")
    if args.build:
        build(OUT, keys, checkpoint)
    labels = read_predictions(OUT, keys, checkpoint)
    print(f"Verified {len(keys)} semantic predictions in official TEST order, shape {labels.shape}")
