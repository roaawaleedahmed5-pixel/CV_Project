import unittest

import numpy as np

from src.descriptors.hog.hog_descriptor import (
    cell_histograms, gradient_components, hog_and_pooled, hog_descriptor,
    normalized_blocks, pooled_hog_descriptor,
)


class TestHogDescriptor(unittest.TestCase):
    def test_constant_and_ramps(self):
        constant = np.full((16, 16, 3), 73, dtype=np.uint8)
        hog, pooled = hog_and_pooled(constant)
        np.testing.assert_array_equal(hog, 0)
        np.testing.assert_array_equal(pooled, 0)
        horizontal = np.broadcast_to(np.arange(16, dtype=np.float32)[None, :, None], (16, 16, 3)).copy()
        gray, dx, dy, magnitude, angle = gradient_components(horizontal)
        np.testing.assert_allclose(gray, np.broadcast_to(np.arange(16), (16, 16)), atol=1e-12)
        np.testing.assert_allclose(dx, 1)
        np.testing.assert_allclose(dy, 0)
        np.testing.assert_allclose(magnitude, 1)
        np.testing.assert_allclose(angle, 0)
        vertical = horizontal.transpose(1, 0, 2).copy()
        _, dx, dy, magnitude, angle = gradient_components(vertical)
        np.testing.assert_allclose(dx, 0)
        np.testing.assert_allclose(dy, 1)
        np.testing.assert_allclose(magnitude, 1)
        np.testing.assert_allclose(angle, 90)

    def test_boundary_differences_and_signed_float(self):
        gray = np.array([[0, 2, 8], [4, 6, 12], [10, 12, 18]], dtype=np.float32)
        image = np.repeat(gray[..., None], 3, axis=2) - 7
        original = image.copy()
        _, dx, dy, magnitude, angle = gradient_components(image)
        np.testing.assert_allclose(dx[1], [2, 4, 6])
        np.testing.assert_allclose(dy[:, 1], [4, 5, 6])
        self.assertAlmostEqual(magnitude[1, 1], np.hypot(4, 5))
        self.assertAlmostEqual(angle[1, 1], np.degrees(np.arctan2(5, 4)))
        np.testing.assert_array_equal(image, original)

    def test_orientation_interpolation_wrap_and_vote_conservation(self):
        mag = np.array([[2., 3., 5., 7.]])
        angle = np.array([[0., 10., 170., 179.]])
        hist = cell_histograms(mag, angle, cell_size=1, bins=9)[0]
        np.testing.assert_allclose(hist[0], [2, 0, 0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(hist[1], [1.5, 1.5, 0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(hist[2], [2.5, 0, 0, 0, 0, 0, 0, 0, 2.5])
        np.testing.assert_allclose(hist[3, 0], 7 * 19 / 20)
        np.testing.assert_allclose(hist[3, 8], 7 / 20)
        self.assertAlmostEqual(hist.sum(), mag.sum())

    def test_cell_assignment_and_block_normalisation(self):
        mag = np.ones((4, 4))
        angle = np.zeros((4, 4))
        hist = cell_histograms(mag, angle, cell_size=2)
        np.testing.assert_array_equal(hist[..., 0], np.full((2, 2), 4))
        np.testing.assert_array_equal(hist[..., 1:], 0)
        blocks = normalized_blocks(hist, epsilon=1e-6)
        np.testing.assert_allclose(blocks[0, 0, :, :, 0], 0.5, atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(blocks[0, 0]), 1)
        np.testing.assert_array_equal(normalized_blocks(np.zeros_like(hist)), 0)

    def test_lengths_pooling_order_and_determinism(self):
        rng = np.random.default_rng(42)
        for size, length in [(64, 1764), (96, 4356), (128, 8100)]:
            image = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
            original = image.copy()
            hog, pooled = hog_and_pooled(image)
            self.assertEqual((hog.shape, pooled.shape), ((length,), (36,)))
            self.assertEqual((hog.dtype, pooled.dtype), (np.float32, np.float32))
            self.assertTrue(np.isfinite(hog).all() and np.isfinite(pooled).all())
            np.testing.assert_allclose(pooled, hog.reshape(size // 8 - 1, size // 8 - 1, 2, 2, 9).mean(axis=(0, 1)).ravel(), atol=1e-6)
            np.testing.assert_array_equal(hog, hog_descriptor(image))
            np.testing.assert_array_equal(pooled, pooled_hog_descriptor(image))
            np.testing.assert_array_equal(image, original)

    def test_configurable_and_invalid_inputs(self):
        image = np.zeros((16, 24, 3), dtype=np.float32)
        hog, pooled = hog_and_pooled(image, cell_size=4, bins=6, block_size=2, block_stride=2)
        self.assertEqual(hog.shape, (2 * 3 * 2 * 2 * 6,))
        self.assertEqual(pooled.shape, (24,))
        for bad in [np.zeros((16, 16)), np.zeros((0, 8, 3)), np.zeros((8, 8, 3), dtype=np.int16), np.full((8, 8, 3), np.nan)]:
            with self.assertRaises(ValueError):
                hog_descriptor(bad)
        with self.assertRaisesRegex(ValueError, "multiples of cell_size"):
            hog_descriptor(np.zeros((15, 16, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "at least block_size"):
            hog_descriptor(np.zeros((8, 8, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            hog_descriptor(image, bins=0)


if __name__ == "__main__":
    unittest.main()
