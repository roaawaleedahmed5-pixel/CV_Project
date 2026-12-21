"""AP scoring and TEST export format, on synthetic data (no dataset or GPU needed)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.instance.data import make_target
from src.instance.evaluate import coco_ap, det_entries, gt_entries, run
from src.semantic.paired import merge


def square(h=40, w=60, y=(10, 30), x=(15, 45)):
    m = np.zeros((h, w), np.uint8)
    m[y[0]:y[1], x[0]:x[1]] = 1
    return m


def as_output(masks, scores):
    from src.instance.data import mask_box
    return {"boxes": torch.tensor(np.stack([mask_box(m) for m in masks])),
            "scores": torch.tensor(scores, dtype=torch.float32),
            "labels": torch.ones(len(masks), dtype=torch.int64),
            "masks": torch.tensor(np.stack(masks), dtype=torch.float32)[:, None]}


def score(gt_masks, outputs):
    images, anns, dets = [], [], []
    for i, (m, out) in enumerate(zip(gt_masks, outputs)):
        im, a = gt_entries(i, make_target(m, i), *m.shape)
        images.append(im); anns += a; dets += det_entries(i, out)
    return coco_ap(images, anns, dets)


class APTests(unittest.TestCase):
    def test_perfect_prediction_scores_one(self):
        m = square()
        r = score([m, m], [as_output([m], [0.9]), as_output([m], [0.8])])
        for k in ("box_ap", "box_ap50", "mask_ap", "mask_ap50"):
            self.assertAlmostEqual(r[k], 1.0, places=6, msg=k)

    def test_no_detections_scores_zero(self):
        empty = {"boxes": torch.zeros(0, 4), "scores": torch.zeros(0),
                 "labels": torch.zeros(0, dtype=torch.int64), "masks": torch.zeros(0, 1, 40, 60)}
        self.assertEqual(score([square()], [empty])["mask_ap"], 0.0)

    def test_shifted_mask_passes_iou_half_but_not_strict(self):
        m = square()
        shifted = square(x=(21, 51))  # IoU = 24/36 = 0.67 with m
        r = score([m], [as_output([shifted], [0.9])])
        self.assertAlmostEqual(r["mask_ap50"], 1.0, places=6)
        self.assertLess(r["mask_ap"], 0.5)

    def test_confident_false_positive_lowers_ap(self):
        m, wrong = square(), square(y=(0, 8), x=(0, 10))
        good = score([m], [as_output([m], [0.5])])["mask_ap"]
        bad = score([m], [as_output([wrong, m], [0.9, 0.5])])["mask_ap"]
        self.assertLess(bad, good)


class FakeModel(torch.nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.outputs = outputs

    def forward(self, images):
        return [self.outputs[int(images[0][0, 0, 0].item())]]


class FakeData:
    def __init__(self, masks):
        self.masks = masks

    def __len__(self):
        return len(self.masks)

    def image_id(self, i):
        return f"img_{i}"

    def __getitem__(self, i):
        m = self.masks[i]
        photo = torch.full((3, *m.shape), float(i))  # pixel value = index for FakeModel
        return photo, make_target(m, i)


class ExportTests(unittest.TestCase):
    def test_export_is_readable_by_member2_paired_evaluator(self):
        m = square()
        blank = np.zeros_like(m)
        outputs = [as_output([m, square(y=(0, 5))], [0.95, 0.2]),  # low-score one not exported
                   as_output([m], [0.7])]                         # image with empty trimap
        with tempfile.TemporaryDirectory() as tmp:
            result = run(FakeModel(outputs), FakeData([m, blank]), "cpu",
                         export_dir=Path(tmp), warmup=0, log_every=0)
            self.assertEqual(result["images_scored"], 1)  # empty-trimap image excluded from AP
            self.assertEqual(result["images_predicted"], 2)
            rule = dict(min_score=0.5, label=1, min_probability=0.5, grid=[256, 256])
            for i in range(2):
                with np.load(Path(tmp) / f"img_{i}.npz", allow_pickle=False) as arrays:
                    self.assertEqual(len(arrays["scores"]), 1)
                    grid, kept = merge(arrays, rule, (m.shape[1], m.shape[0]))
                self.assertEqual(kept, 1)
                self.assertEqual(grid.shape, (256, 256))
        self.assertAlmostEqual(result["mask_ap"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
