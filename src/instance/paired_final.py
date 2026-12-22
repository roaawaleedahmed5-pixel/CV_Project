"""Paired TEST comparison against Member 2's FINAL U-Net (ResNet-50, trial F).

python -m src.instance.paired_final

Recomputes per-photo pet IoU from the raw predictions of all three models on
the same 3,669 TEST photos, with the protocol fixed before any TEST run
(results/semantic/before_test.json): ground truth = trimap 1, 256 x 256
grid, Mask R-CNN detections with score >= 0.5 merged by union.

  U-Net ResNet-18 (original):  results/semantic/test_predictions.npz
  U-Net ResNet-50 F (final):   results/semantic_final/test_predictions.npz
  Mask R-CNN (selected):       .cache/instance/test_export/<id>.npz

Checks that the pooled counts reproduce both members' published numbers,
then writes results/instance/paired_final/: per_image.csv, summary.json.
"""
import csv
import json

import numpy as np
from PIL import Image
from scipy.stats import wilcoxon

from src.semantic.bundle import read_predictions
from src.semantic.data import OUT as SEMANTIC, RAW, digest, resize_mask, rows
from src.semantic.paired import merge, overlap

from .common import CACHE, RESULTS, write_json

FINAL = SEMANTIC.parent / "semantic_final"
OUT = RESULTS / "paired_final"
EXPORT = CACHE / "test_export"
MODELS = ("unet_r18", "unet_r50", "maskrcnn")


def load_semantic():
    records = rows("test")
    ids = [r["image_id"] for r in records]
    r18 = read_predictions(SEMANTIC, ids, json.loads((SEMANTIC / "test.json").read_text(encoding="utf-8-sig"))["checkpoint_sha256"])
    meta = json.loads((FINAL / "test_predictions.json").read_text(encoding="utf-8-sig"))
    if digest(FINAL / "test_predictions.npz") != meta["sha256"]:
        raise ValueError("Final U-Net prediction archive changed")
    with np.load(FINAL / "test_predictions.npz", allow_pickle=False) as a:
        if a["image_ids"].tolist() != ids:
            raise ValueError("Final U-Net predictions are not in manifest order")
        r50 = a["labels"]
    return records, r18, r50, meta


def compute():
    rule = json.loads((SEMANTIC / "before_test.json").read_text(encoding="utf-8-sig"))["protocol"]
    records, r18, r50, meta = load_semantic()
    table = []
    for i, rec in enumerate(records):
        key = rec["image_id"]
        with Image.open(RAW / rec["trimap_relative_path"]) as m:
            y, size = resize_mask(m), m.size
        with np.load(EXPORT / f"{key}.npz", allow_pickle=False) as a:
            inst, kept = merge(a, rule, size)
        row = dict(image_id=key, maskrcnn_kept=kept)
        for name, pred in zip(MODELS, (r18[i] == 0, r50[i] == 0, inst)):
            hit, union, iou = overlap(y, pred, rule["border"])
            row.update({f"{name}_intersection": hit, f"{name}_union": union, f"{name}_iou": iou})
        table.append(row)
    return rule, table, meta


def pooled(table, name):
    return sum(r[f"{name}_intersection"] for r in table) / sum(r[f"{name}_union"] for r in table)


def compare(table, a, b, seed=42, draws=2000):
    """a minus b, paired over the same photos."""
    ia = np.array([r[f"{a}_iou"] for r in table], float); ib = np.array([r[f"{b}_iou"] for r in table], float)
    counts = np.array([[r[f"{a}_intersection"], r[f"{a}_union"], r[f"{b}_intersection"], r[f"{b}_union"]]
                       for r in table], np.int64)
    rng = np.random.default_rng(seed); boots = []
    for _ in range(draws):
        x = counts[rng.integers(0, len(table), len(table))].sum(0)
        boots.append(x[0] / x[1] - x[2] / x[3])
    d = ia - ib
    return dict(direction=f"{a} minus {b}", pooled_difference=pooled(table, a) - pooled(table, b),
                pooled_difference_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                first_better=int((d > 1e-12).sum()), second_better=int((d < -1e-12).sum()),
                ties=int((np.abs(d) <= 1e-12).sum()), median_difference=float(np.median(d)),
                wilcoxon_p=float(wilcoxon(ia, ib).pvalue), resampling=f"{draws} paired photo resamples, seed {seed}")


def main():
    rule, table, meta = compute()
    summary = dict(images=len(table), protocol=rule, final_unet_checkpoint_sha256=meta["checkpoint_sha256"], models={})
    for name in MODELS:
        v = np.array([r[f"{name}_iou"] for r in table], float)
        summary["models"][name] = dict(
            intersection=sum(r[f"{name}_intersection"] for r in table), union=sum(r[f"{name}_union"] for r in table),
            pooled_iou=pooled(table, name), mean_image_iou=float(v.mean()), median_image_iou=float(np.median(v)),
            below_half=int((v < 0.5).sum()))
    # The recomputation must reproduce both members' published pooled scores.
    published = json.loads((FINAL / "paired_summary.json").read_text(encoding="utf-8-sig"))["models"]
    for ours, theirs in (("unet_r18", "ResNet18"), ("unet_r50", "ResNet50"), ("maskrcnn", "MaskRCNN")):
        for k in ("intersection", "union"):
            if summary["models"][ours][k] != published[theirs][k]:
                raise ValueError(f"{ours} {k} does not reproduce the published value")
    summary["maskrcnn_vs_final_unet"] = compare(table, "maskrcnn", "unet_r50")
    summary["maskrcnn_vs_original_unet"] = compare(table, "maskrcnn", "unet_r18")
    kept = np.array([r["maskrcnn_kept"] for r in table])
    summary["maskrcnn_detections_kept"] = dict(zero=int((kept == 0).sum()), one=int((kept == 1).sum()),
                                               two_plus=int((kept >= 2).sum()))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    write_json(OUT / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "protocol"}, indent=1))


if __name__ == "__main__":
    main()
