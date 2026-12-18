"""Small, offline fixtures. No model weights or original images required."""
import unittest
import numpy as np
from PIL import Image

from src.semantic.data import resize_mask, rows, SIZES
from src.semantic.metrics import confusion, scores


class SemanticTests(unittest.TestCase):
    def test_palette_indices_and_nearest(self):
        mask = Image.fromarray(np.array([[1, 2], [3, 1]], np.uint8))
        mask.putpalette([0, 0, 0] * 256)
        expected = np.repeat(np.repeat([[0, 1], [2, 0]], 128, 0), 128, 1)
        actual = resize_mask(mask)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.uint8)

    def test_illegal_ids_fail_before_resize(self):
        for bad in (0, 4, 255):
            mask = Image.fromarray(np.array([[bad, 1], [2, 3]], np.uint8))
            with self.assertRaises(ValueError):
                resize_mask(mask, (1, 1))

    def test_pooled_iou(self):
        y = np.array([0, 0, 1, 1, 2, 2])
        p = np.array([0, 1, 1, 1, 0, 2])
        cm = confusion(y[:2], p[:2]) + confusion(y[2:], p[2:])
        np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        got = scores(cm)
        for k, v in dict(pet_iou=1/3, background_iou=2/3, border_iou=1/2,
                         pixel_accuracy=4/6, mean_iou=.5).items():
            self.assertAlmostEqual(got[k], v)
        self.assertEqual(scores(confusion(y, y))["mean_iou"], 1)
        with self.assertRaises(ValueError):
            confusion(y, p[:2])

    def test_manifest_order_and_disjointness(self):
        all_ids = [r["image_id"] for s in SIZES for r in rows(s)]
        self.assertEqual(len(set(all_ids)), 7349)
