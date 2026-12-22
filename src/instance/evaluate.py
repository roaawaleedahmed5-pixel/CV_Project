"""Run the model over a split and score box/mask AP with pycocotools.

AP uses every detection the model returns (confidence-ranked, score >= the
model's 0.05 floor). Images whose trimap has no pet are excluded from AP by
the pre-registered rule, but can still be exported for the paired comparison.
"""
import contextlib
import io
import time
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .common import sync

METRICS = ["box_ap", "box_ap50", "mask_ap", "mask_ap50"]


def rle(binary: np.ndarray) -> dict:
    encoded = mask_utils.encode(np.asfortranarray(binary.astype(np.uint8)))
    encoded["counts"] = encoded["counts"].decode("ascii")
    return encoded


def xywh(box) -> list:
    x1, y1, x2, y2 = (float(v) for v in box)
    return [x1, y1, x2 - x1, y2 - y1]


def gt_entries(index: int, target: dict, height: int, width: int):
    image = {"id": index, "height": height, "width": width}
    anns = [{"id": index * 10 + k + 1, "image_id": index, "category_id": 1, "iscrowd": 0,
             "bbox": xywh(box), "area": float(area), "segmentation": rle(mask.numpy())}
            for k, (box, area, mask) in enumerate(zip(target["boxes"], target["area"], target["masks"]))]
    return image, anns


def det_entries(index: int, output: dict) -> list:
    return [{"image_id": index, "category_id": int(label), "score": float(score),
             "bbox": xywh(box), "segmentation": rle((mask[0] >= 0.5).numpy())}
            for box, score, label, mask in zip(output["boxes"], output["scores"],
                                               output["labels"], output["masks"])]


def coco_ap(images: list, annotations: list, detections: list) -> dict:
    """Standard COCO AP: '_ap' averages IoU 0.50:0.05:0.95, '_ap50' uses IoU 0.50."""
    if not images:
        raise ValueError("No images to score")
    gt = COCO()
    gt.dataset = {"images": images, "annotations": annotations,
                  "categories": [{"id": 1, "name": "pet"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        if not detections:
            return {k: 0.0 for k in METRICS}
        dt = gt.loadRes(detections)
        out = {}
        for kind in ("bbox", "segm"):
            ev = COCOeval(gt, dt, kind)
            ev.params.imgIds = [im["id"] for im in images]
            ev.evaluate(); ev.accumulate(); ev.summarize()
            name = "box" if kind == "bbox" else "mask"
            out[f"{name}_ap"], out[f"{name}_ap50"] = float(ev.stats[0]), float(ev.stats[1])
    return out


def clip_boxes(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    """Clip to the photo. Rescaling to original size can leave an edge at
    e.g. 241.00001 for a 241-px-wide photo (float rounding)."""
    return np.clip(boxes, 0, np.array([w, h, w, h], dtype=np.float32))


@torch.no_grad()
def run(model, dataset, device, export_dir: Path | None = None, export_score_floor: float = 0.5,
        warmup: int = 5, limit: int | None = None, log_every: int = 200) -> dict:
    """Predict every image one at a time (batch 1, like deployment).

    Timing covers moving the photo to the GPU, the forward pass and resizing
    predictions back to the original size, with GPU synchronisation. It
    excludes disk reads, AP scoring and export. The first `warmup` images are
    not timed.
    """
    model.eval()
    images, annotations, detections, times = [], [], [], []
    n = len(dataset) if limit is None else min(limit, len(dataset))
    if export_dir:
        export_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        photo, target = dataset[i]
        sync(); t0 = time.perf_counter()
        output = model([photo.to(device)])[0]
        sync()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
        output = {k: v.cpu() for k, v in output.items()}
        if len(target["boxes"]):  # empty-trimap images are not AP-scored
            image, anns = gt_entries(i, target, *photo.shape[1:])
            images.append(image); annotations += anns
            detections += det_entries(i, output)
        if export_dir:
            keep = output["scores"] >= export_score_floor
            h, w = photo.shape[1:]
            np.savez_compressed(
                export_dir / f"{dataset.image_id(i)}.npz",
                masks=output["masks"][keep][:, 0].numpy().astype(np.float32),
                boxes=clip_boxes(output["boxes"][keep].numpy().astype(np.float32), w, h),
                scores=output["scores"][keep].numpy().astype(np.float32),
                labels=output["labels"][keep].numpy())
        if log_every and (i + 1) % log_every == 0:
            print(f"  evaluated {i + 1}/{n}", flush=True)
    result = coco_ap(images, annotations, detections)
    result.update(images_predicted=n, images_scored=len(images),
                  ms_per_image=1000 * float(np.mean(times)) if times else None)
    return result
