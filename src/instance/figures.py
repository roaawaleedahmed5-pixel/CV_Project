"""Report figures from saved TEST outputs (no network is run).

python -m src.instance.figures

Needs results/instance/paired/paired_per_image.csv (from src.semantic.paired),
the U-Net bundle results/semantic/test_predictions.npz and the Mask R-CNN
export in .cache/instance/test_export. Writes into results/instance/paired/:
  extremes.png    largest per-image IoU gaps in each direction (paired 256 grid)
  detections.png  Mask R-CNN instance output (boxes, scores, masks) at original size
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.data_loader import load_rgb
from src.semantic.bundle import read_predictions
from src.semantic.data import OUT as SEMANTIC, RAW, resize_mask, rows
from src.semantic.paired import merge

from .common import CACHE, RESULTS

PAIRED = RESULTS / "paired"
EXPORT = CACHE / "test_export"


def load_table():
    with (PAIRED / "paired_per_image.csv").open() as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def extremes(records, table, rule, k=3):
    ids = [r["image_id"] for r in records]
    gap = {i: float(table[i]["instance_iou"]) - float(table[i]["semantic_iou"]) for i in ids}
    order = sorted(ids, key=gap.get)
    chosen = [("U-Net better", i) for i in order[:k]] + [("Mask R-CNN better", i) for i in order[::-1][:k]]
    sha = json.loads((SEMANTIC / "test.json").read_text(encoding="utf-8-sig"))["checkpoint_sha256"]
    unet = read_predictions(SEMANTIC, ids, sha)
    by_id = {r["image_id"]: (n, r) for n, r in enumerate(records)}
    fig, ax = plt.subplots(len(chosen), 4, figsize=(12, 3 * len(chosen)))
    for row, (label, key) in enumerate(chosen):
        n, rec = by_id[key]
        with Image.open(RAW / rec["trimap_relative_path"]) as m:
            gt, size = resize_mask(m) == 0, m.size
        photo = Image.fromarray(load_rgb(RAW / rec["image_relative_path"])).resize(tuple(rule["grid"]))
        with np.load(EXPORT / f"{key}.npz") as a:
            inst, kept = merge(a, rule, size)
        t = table[key]
        panels = [(photo, f"{key}\n({label})"), (gt, "ground truth"),
                  (unet[n] == 0, f"U-Net  IoU {float(t['semantic_iou']):.2f}"),
                  (inst, f"Mask R-CNN  IoU {float(t['instance_iou']):.2f}  ({kept} det.)")]
        for c, (img, title) in enumerate(panels):
            ax[row, c].imshow(img, cmap="gray" if c else None); ax[row, c].set_title(title, fontsize=11)
            ax[row, c].axis("off")
    fig.suptitle("TEST: largest per-image IoU differences (256x256 paired grid)", fontweight="bold")
    fig.tight_layout(); fig.savefig(PAIRED / "extremes.png", dpi=130); plt.close(fig)
    return chosen


def detections(records, ids, max_dets=2):
    """Each detection on its own panel (mask + box, IoU vs the answer key), then the merged mask."""
    by_id = {r["image_id"]: r for r in records}
    cols = 3 + max_dets
    fig, ax = plt.subplots(len(ids), cols, figsize=(3.6 * cols, 3.3 * len(ids)))
    for row, key in enumerate(ids):
        rec = by_id[key]
        photo = load_rgb(RAW / rec["image_relative_path"])
        with Image.open(RAW / rec["trimap_relative_path"]) as m:
            gt = np.asarray(m) == 1
        with np.load(EXPORT / f"{key}.npz") as d:
            masks, boxes, scores = d["masks"] >= 0.5, d["boxes"], d["scores"]

        def iou(p):
            union = (p | gt).sum()
            return (p & gt).sum() / union if union else float("nan")
        panels = [(photo, f"{key}", None), (gt, "answer key (pet = white)", None)]
        for j in range(max_dets):
            if j < len(scores):
                panels.append((masks[j], f"detection {j + 1}: score {scores[j]:.2f}\nIoU {iou(masks[j]):.2f}", boxes[j]))
            else:
                panels.append((np.zeros_like(gt), f"detection {j + 1}: none", None))
        merged = masks.any(0) if len(scores) else np.zeros_like(gt)
        panels.append((merged, f"merged (scored in paired test)\nIoU {iou(merged):.2f}", None))
        for c, (img, title, box) in enumerate(panels):
            a = ax[row, c]
            a.imshow(img, cmap="gray" if c else None, vmin=0, vmax=1) if c else a.imshow(img)
            if box is not None:
                a.add_patch(plt.Rectangle(box[:2], *(box[2:] - box[:2]), fill=False, color="red", lw=2))
            a.set_title(title, fontsize=11); a.axis("off")
    fig.suptitle("Mask R-CNN TEST output: each detection = box (red) + score + mask; detections >= 0.5 shown",
                 fontweight="bold")
    fig.tight_layout(); fig.savefig(PAIRED / "detections.png", dpi=130); plt.close(fig)


def main():
    records = rows("test")
    table = load_table()
    rule = json.loads((SEMANTIC / "before_test.json").read_text(encoding="utf-8-sig"))["protocol"]
    chosen = extremes(records, table, rule)
    multi = sorted((k for k, r in table.items() if int(r["kept"]) >= 2),
                   key=lambda k: -float(table[k]["instance_iou"]))
    typical = sorted(table, key=lambda k: abs(float(table[k]["instance_iou"]) - 0.90))[:1]
    picks = typical + multi[:2] + [chosen[0][1]]
    detections(records, picks)
    print("extremes:", chosen, "\ndetections:", picks)


if __name__ == "__main__":
    main()
