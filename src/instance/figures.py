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
            ax[row, c].imshow(img, cmap="gray" if c else None); ax[row, c].set_title(title, fontsize=9)
            ax[row, c].axis("off")
    fig.suptitle("TEST: largest per-image IoU differences (256x256 paired grid)", fontweight="bold")
    fig.tight_layout(); fig.savefig(PAIRED / "extremes.png", dpi=90); plt.close(fig)
    return chosen


def detections(records, table, ids):
    by_id = {r["image_id"]: r for r in records}
    fig, ax = plt.subplots(1, len(ids), figsize=(4.5 * len(ids), 4.5))
    colors = plt.cm.tab10.colors
    for a, key in zip(np.atleast_1d(ax), ids):
        photo = load_rgb(RAW / by_id[key]["image_relative_path"]).astype(float) / 255
        with np.load(EXPORT / f"{key}.npz") as d:
            masks, boxes, scores = d["masks"], d["boxes"], d["scores"]
        for j, (m, b, s) in enumerate(zip(masks, boxes, scores)):
            col = np.array(colors[j % 10])
            photo[m >= 0.5] = 0.55 * photo[m >= 0.5] + 0.45 * col
            a.add_patch(plt.Rectangle(b[:2], *(b[2:] - b[:2]), fill=False, color=col, lw=2))
            a.text(b[0], b[1], f"pet {s:.2f}", color="white", fontsize=8, backgroundcolor=col)
        a.imshow(photo); a.axis("off")
        a.set_title(f"{key}: {len(scores)} detection(s) >= 0.5\npaired IoU {float(table[key]['instance_iou']):.2f}",
                    fontsize=9)
    fig.suptitle("Mask R-CNN TEST output: one box + score + mask per detected animal", fontweight="bold")
    fig.tight_layout(); fig.savefig(PAIRED / "detections.png", dpi=90); plt.close(fig)


def main():
    records = rows("test")
    table = load_table()
    rule = json.loads((SEMANTIC / "before_test.json").read_text(encoding="utf-8-sig"))["protocol"]
    chosen = extremes(records, table, rule)
    multi = sorted((k for k, r in table.items() if int(r["kept"]) >= 2),
                   key=lambda k: -float(table[k]["instance_iou"]))
    typical = sorted(table, key=lambda k: abs(float(table[k]["instance_iou"]) - 0.90))[:1]
    picks = typical + multi[:2] + [chosen[0][1]]
    detections(records, table, picks)
    print("extremes:", chosen, "\ndetections:", picks)


if __name__ == "__main__":
    main()
