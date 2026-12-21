"""Read the fixed splits, check all pairs and cache resized byte arrays."""
import csv
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from src.data_loader import load_rgb

MANIFEST = Path("data/manifests")
RAW = Path(os.environ.get("PET_RAW_ROOT", "data/raw")).expanduser()
CACHE = Path(".cache/semantic")
OUT = Path(os.environ.get("PET_SEG_OUT", "results/semantic"))
SIZES = {"train": 2944, "val": 736, "test": 3669}
CLASSES = ("pet", "background", "border")
COLORS = np.array([[22, 181, 158], [35, 52, 83], [255, 183, 60]], np.uint8)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for attempt in range(10):
        try:
            temp.replace(path)
            break
        except PermissionError:  # Windows can briefly lock the old log while a reader closes it.
            if attempt == 9:
                raise
            time.sleep(.25)


def rows(split):
    path = MANIFEST / f"{split}.csv"
    info = json.loads((MANIFEST / "split_info.json").read_text())
    if digest(path) != info["exported_file_sha256"][path.name]:
        raise ValueError(f"Manifest hash mismatch: {path}")
    with path.open(newline="", encoding="utf8") as f:
        records = list(csv.DictReader(f))
    ids = [row["image_id"] for row in records]
    if (len(set(ids)) != SIZES[split] or len(ids) != SIZES[split] or
            ids != (MANIFEST / f"{split}_ids.txt").read_text().splitlines()):
        raise ValueError(f"Invalid {split} count, IDs or order")
    for row, key in zip(records, ids):
        if (row["split"] != split or row["image_relative_path"] != f"images/{key}.jpg"
                or row["trimap_relative_path"] != f"annotations/trimaps/{key}.png"):
            raise ValueError(f"Mismatched pair: {row}")
    return records


def resize_mask(mask, size=(256, 256)):
    """Preserve palette indices. Official 1/2/3 become 0/1/2."""
    a = np.asarray(mask)
    if a.ndim != 2 or a.dtype != np.uint8 or a.min() < 1 or a.max() > 3:
        raise ValueError("Expected single-channel Oxford trimap with indices 1, 2, 3")
    return np.asarray(mask.resize(size, Image.Resampling.NEAREST)) - 1


class Pets:
    def __init__(self, split, root=RAW):
        self.records = rows(split)
        self.root = root

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        row = self.records[i]
        rgb = load_rgb(self.root / row["image_relative_path"])
        with Image.open(self.root / row["trimap_relative_path"]) as mask:
            if mask.size != rgb.shape[:2][::-1]:
                raise ValueError(f"Size mismatch: {row['image_id']} {mask.size} {rgb.shape}")
            y = resize_mask(mask)
        x = Image.fromarray(rgb).resize((256, 256), Image.Resampling.BILINEAR)
        return np.asarray(x), y, row["image_id"]


def prepare():
    datasets = {s: Pets(s) for s in SIZES}
    ids = {s: {r["image_id"] for r in ds.records} for s, ds in datasets.items()}
    if len(set.union(*ids.values())) != sum(SIZES.values()):
        raise ValueError("Overlapping splits")
    for name, keys in [("trainval", ids["train"] | ids["val"]), ("test", ids["test"])]:
        lines = (RAW / f"annotations/{name}.txt").read_text().splitlines()
        if keys != {line.split()[0] for line in lines}:
            raise ValueError(f"Official {name} membership mismatch")
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"classes": CLASSES, "size": 256, "official_membership_and_disjoint": True}
    for split, ds in datasets.items():
        def decode(i):
            x, y, key = ds[i]
            buf[i, :, :, :3], buf[i, :, :, 3] = x, y
            if split == "train" and i in (0, 550, 1300, 2170):
                overlay = np.where((y == 1)[..., None], x, x * .49 + COLORS[y] * .51)
                Image.fromarray(np.hstack([x, overlay.astype("uint8"), COLORS[y]])).save(
                    OUT / f"train_{key}.png")
            return np.bincount(y.ravel(), minlength=3)

        path = CACHE / f"{split}.npy"
        buf = np.lib.format.open_memmap(path.with_suffix(".tmp"), mode="w+", dtype="uint8",
                                        shape=(len(ds), 256, 256, 4))
        with ThreadPoolExecutor(6) as pool:
            counts = sum(pool.map(decode, range(len(ds))))
        buf.flush()
        del buf
        path.with_suffix(".tmp").replace(path)
        report[split] = dict(images=len(ds), pixels=counts.tolist(), sha256=digest(path),
                             manifest_sha256=digest(MANIFEST / f"{split}.csv"))
        save(OUT / "data_checks.json", report)
        print(split, report[split], flush=True)


if __name__ == "__main__":
    prepare()
