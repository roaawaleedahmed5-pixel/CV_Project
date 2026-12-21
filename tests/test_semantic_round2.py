"""Offline CPU checks for the second study. No raw photos or weights needed."""
import unittest
import numpy as np
import torch

from src.semantic.model import UNet
from src.semantic.round2 import weights, warp, jitter


class FurtherExperiments(unittest.TestCase):
    def test_relative_weights(self):
        np.testing.assert_allclose(weights([16, 256, 1]), [2, 1, 4])
        with self.assertRaises(ValueError):
            weights([1, 2, 0])

    def test_paired_crop_and_nearest(self):
        # Center crop a single-channel step repeated in the image and label.
        mask = torch.zeros(2, 16, 16, 1, dtype=torch.uint8)
        mask[:, :, 8:] = 2
        x = torch.cat([mask.repeat(1, 1, 1, 3)*100, mask], dim=3)
        theta = torch.tensor([[[.75, 0., -.25], [0., .75, 0.]],
                              [[.75, 0., .25], [0., .75, 0.]]])
        rgb, label = warp(x, theta)
        self.assertEqual(set(label.unique().tolist()), {0, 2})
        self.assertTrue(torch.equal(rgb[..., :1] > 100, label == 2))
        self.assertTrue(((rgb > 0) & (rgb < 200)).any())
        self.assertGreater(label[1].sum(), label[0].sum())

    def test_jitter_repeatability(self):
        sample = torch.randint(0, 3, (16, 32, 32, 4), dtype=torch.uint8)
        sample[..., :3] *= 120
        a, b = [jitter(sample, torch.Generator().manual_seed(42)) for _ in range(2)]
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(set(a[..., 3].unique().tolist()), {0, 1, 2})
        self.assertEqual(a.shape, sample.shape)
        self.assertEqual(a.dtype, torch.uint8)

    def test_both_encoders(self):
        torch.set_num_threads(2)
        with torch.inference_mode():
            for depth in (18, 34):
                model = UNet(pretrained=False, depth=depth).eval()
                z = model(torch.rand(1, 3, 256, 256))
                self.assertEqual(z.shape, (1, 3, 256, 256))
                self.assertTrue(torch.isfinite(z).all())
                del model
