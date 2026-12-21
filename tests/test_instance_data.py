"""Instance-segmentation targets. The synthetic tests need no dataset."""
import os
import unittest
from pathlib import Path

import numpy as np
import torch

from src.instance.data import (PetInstanceDataset, hflip, make_target, mask_box,
                               pet_mask)

RAW = Path(os.environ.get("PET_RAW_ROOT", "data/raw"))
EMPTY_TRAIN = {"Egyptian_Mau_162", "Egyptian_Mau_165", "Egyptian_Mau_196", "leonberger_18",
               "miniature_pinscher_14", "saint_bernard_108"}


class TargetTests(unittest.TestCase):
    def test_border_and_background_are_not_pet(self):
        trimap = np.array([[1, 2], [3, 1]], np.uint8)
        np.testing.assert_array_equal(pet_mask(trimap), [[1, 0], [0, 1]])

    def test_box_has_exclusive_maxima(self):
        mask = np.zeros((10, 10), np.uint8)
        mask[7, 4] = 1
        np.testing.assert_array_equal(mask_box(mask), [4, 7, 5, 8])
        mask[2:5, 1:9] = 1
        np.testing.assert_array_equal(mask_box(mask), [1, 2, 9, 8])

    def test_empty_mask_cannot_be_boxed(self):
        with self.assertRaises(ValueError):
            mask_box(np.zeros((4, 4), np.uint8))

    def test_target_format(self):
        mask = np.zeros((6, 8), np.uint8)
        mask[1:3, 2:5] = 1
        t = make_target(mask, 3)
        self.assertEqual(t["boxes"].shape, (1, 4))
        self.assertEqual(t["boxes"].dtype, torch.float32)
        self.assertEqual(t["masks"].shape, (1, 6, 8))
        self.assertEqual(t["labels"].tolist(), [1])
        self.assertEqual(t["area"].item(), 6)
        self.assertEqual(t["image_id"], 3)

    def test_flip_keeps_photo_mask_and_box_aligned(self):
        mask = np.zeros((5, 9), np.uint8)
        mask[1:4, 0:3] = 1  # pet on the left
        image = torch.from_numpy(mask).float()[None].repeat(3, 1, 1)  # photo = mask
        flipped, t = hflip(image, make_target(mask, 0))
        np.testing.assert_array_equal(t["masks"][0].numpy(), mask[:, ::-1])
        self.assertTrue(torch.equal(flipped[0], t["masks"][0].float()))
        # the box recomputed from the flipped mask equals the flipped box
        np.testing.assert_array_equal(t["boxes"][0].numpy(), mask_box(t["masks"][0].numpy()))
        np.testing.assert_array_equal(t["boxes"][0].numpy(), [6, 1, 9, 4])


@unittest.skipUnless((RAW / "annotations" / "trimaps").is_dir(), "Oxford dataset not available")
class RealDataTests(unittest.TestCase):
    def test_empty_trimaps_excluded_by_rule(self):
        train = PetInstanceDataset("train")
        self.assertEqual(set(train.excluded), EMPTY_TRAIN)
        self.assertEqual(len(train), 2944 - 6)
        self.assertEqual(PetInstanceDataset("val").excluded, ["saint_bernard_15"])

    def test_real_item_is_consistent(self):
        image, t = PetInstanceDataset("val")[0]
        self.assertEqual(image.dtype, torch.float32)
        self.assertTrue(0 <= image.min() and image.max() <= 1)
        self.assertEqual(tuple(image.shape[1:]), tuple(t["masks"].shape[1:]))
        np.testing.assert_array_equal(t["boxes"][0].numpy(), mask_box(t["masks"][0].numpy()))


if __name__ == "__main__":
    unittest.main()
