"""Audit saved semantic masks or compare to Member 3 without rerunning either network."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .data import CACHE, OUT, RAW, MANIFEST, rows, digest, resize_mask, save
from .metrics import confusion, scores


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)


def merge(arrays, rule, original_size):
    """Post-NMS probabilities in the original full photo coordinate system."""
    masks, boxes, scores_, labels = [arrays[k] for k in ("masks", "boxes", "scores", "labels")]
    n = len(scores_)
    w, h = original_size
    if (masks.shape != (n, h, w) or boxes.shape != (n, 4) or
            scores_.shape != (n,) or labels.shape != (n,) or
            not all(np.isfinite(a).all() for a in (masks, boxes, scores_, labels)) or
            not all(((a >= 0) & (a <= 1)).all() for a in (scores_, masks)) or
            (boxes[:, :2] > boxes[:, 2:]).any() or (boxes < 0).any() or
            (boxes[:, 2:] > [w, h]).any()):
        raise ValueError("Invalid original-size detection arrays")
    keep = (scores_ >= rule["min_score"]) & (labels == rule["label"])
    binary = (masks[keep] >= rule["min_probability"]).any(0)
    grid = Image.fromarray(binary).resize(tuple(rule["grid"]), Image.Resampling.NEAREST)
    return np.asarray(grid), int(keep.sum())


def overlap(y, pred, border):
    if pred.shape != y.shape or pred.dtype != bool or border not in ("nonpet", "ignore"):
        raise ValueError("Bad grid, mask type or border convention")
    gt = y == 0
    if border == "ignore":
        pred = pred & (y != 2)
    hit, union = int((gt & pred).sum()), int((gt | pred).sum())
    return hit, union, hit/union if union else None


def compare(folder=None):
    rule = read_json(OUT / "before_test.json")["protocol"]
    test = read_json(OUT / "test.json")
    records = rows("test")
    ids = {r["image_id"] for r in records}
    if digest(MANIFEST / "test_ids.txt") != test["test_ids_sha256"]:
        raise ValueError("Changed TEST IDs")
    for sub in ["pet_masks", "trimaps"]:
        if {p.stem for p in (OUT / sub).glob("*.png")} != ids:
            raise ValueError(f"Missing or extra {sub} IDs")
    meta = None
    if folder:
        meta = read_json(folder / "settings.json")
        for field in ["checkpoint_sha256", "target_border", "nms_iou", "score_floor",
                      "detections_per_image", "image_transform", "mask_transform"]:
            if meta.get(field) in (None, ""):
                raise ValueError(f"Missing setting {field}")
        if (meta["protocol"] != rule or meta["test_ids_sha256"] != test["test_ids_sha256"]
                or meta.get("confirmed") is not True or not 0 <= meta["score_floor"] <= rule["min_score"]
                or not 0 <= meta["nms_iou"] <= 1 or meta["detections_per_image"] < 1
                or len(meta["checkpoint_sha256"]) != 64):
            raise ValueError("Unconfirmed or incompatible protocol, split or score floor")
        if {p.stem for p in folder.glob("*.npz")} != ids:
            raise ValueError("Expected one NPZ per TEST ID, including zero detections")
    table, examples = [], []
    cm = np.zeros((3, 3), np.int64)
    data = np.load(CACHE / "test.npy", mmap_mode="r")
    for i, record in enumerate(records):
        key = record["image_id"]
        with Image.open(RAW / record["trimap_relative_path"]) as mask:
            y = resize_mask(mask)
            size = mask.size
        with Image.open(OUT / "trimaps" / (key + ".png")) as f:
            labels = np.array(f)
        with Image.open(OUT / "pet_masks" / (key + ".png")) as f:
            pet = np.array(f)
        if not np.array_equal(pet, (labels == 0)*255) or not np.array_equal(y, data[i, ..., 3]):
            raise ValueError(f"Mask mismatch for {key}")
        cm += confusion(y, labels)
        preds = {"semantic": pet == 255}
        row = dict(image_id=key)
        if folder:
            with np.load(folder / (key + ".npz"), allow_pickle=False) as arrays:
                preds["instance"], row["kept"] = merge(arrays, rule, size)
        for name, pred in preds.items():
            hit, union, iou = overlap(y, pred, rule["border"])
            row.update({name+"_intersection": hit, name+"_union": union, name+"_iou": iou})
        table.append(row)
        if folder and i in rule["example_indices_zero_based"]:
            examples.append((key, [data[i, ..., :3]] + [np.repeat((m*255).astype("uint8")[..., None],
                            3, axis=2) for m in [y == 0, *preds.values()]]))
    if cm.tolist() != test["confusion"] or any(test[k] != v for k, v in scores(cm).items()):
        raise ValueError("Exported masks disagree with TEST metrics")
    summary = dict(n=len(table), rule=rule, instance_settings=meta,
                   status="paired" if folder else "semantic verified, Member 3 pending")
    for name in preds:
        hits = sum(r[name+"_intersection"] for r in table)
        unions = sum(r[name+"_union"] for r in table)
        values = [r[name+"_iou"] for r in table if r[name+"_iou"] is not None]
        summary[name] = dict(intersection=hits, union=unions, pooled_iou=hits/unions,
                             mean_image_iou=float(np.mean(values)), defined_images=len(values))
    stem = "paired" if folder else "semantic_pet"
    write_csv(OUT / f"{stem}_per_image.csv", table)
    save(OUT / f"{stem}_summary.json", summary)
    if folder:
        from .report import gallery
        gallery("paired_examples.png", examples, ["Photo", "Ground truth", "U-Net", "Mask R-CNN"])
        write_csv(OUT / "paired_iou.csv", [dict(model=k, **summary[k]) for k in preds])
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--member3", type=Path)
    compare(parser.parse_args().member3)
