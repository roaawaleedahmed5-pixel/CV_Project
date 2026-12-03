import unittest

import numpy as np

from src.preprocessing.intensity_normalisation import normalise_intensity
from src.descriptors.texture.texture_descriptor import extract_glcm, extract_lbp, lbp_code_image


def rgb(grayscale):
    return np.repeat(np.asarray(grayscale, dtype=np.uint8)[..., None], 3, axis=2)


class LBPTests(unittest.TestCase):
    def test_uniform_code_counts_ones_and_is_rotation_invariant(self):
        image = rgb([[0, 200, 200], [0, 50, 200], [0, 0, 0]])
        self.assertEqual(lbp_code_image(image).item(), 3)
        self.assertEqual(lbp_code_image(np.rot90(image)).item(), 3)

    def test_nonuniform_pattern_goes_into_last_bin(self):
        image = rgb([[0, 200, 0], [200, 50, 200], [0, 200, 0]])
        self.assertEqual(lbp_code_image(image).item(), 9)

    def test_constant_histograms_and_valid_interior(self):
        image = np.full((7, 9, 3), 128, dtype=np.uint8)
        self.assertEqual(lbp_code_image(image).shape, (5, 7))
        expected = np.zeros((5, 10), dtype=np.float32)
        expected[:, 8] = 1
        np.testing.assert_array_equal(extract_lbp(image).reshape(5, 10), expected)

    def test_cell_histograms_follow_row_major_order(self):
        image = rgb((np.arange(80).reshape(8, 10) * 11) % 256)
        codes = lbp_code_image(image)
        regions = [codes, codes[:3, :4], codes[:3, 4:], codes[3:, :4], codes[3:, 4:]]
        expected = [np.bincount(region.ravel(), minlength=10) / region.size for region in regions]
        np.testing.assert_allclose(extract_lbp(image).reshape(5, 10), expected, atol=1e-7)


class GLCMTests(unittest.TestCase):
    def test_constant_gray_has_known_statistics(self):
        image = np.full((8, 8, 3), 160, dtype=np.uint8)
        expected = np.tile([0, 1, 1, 1, 0], (8, 1))
        np.testing.assert_array_equal(extract_glcm(image).reshape(8, 5), expected)

    def test_vertical_stripes_separate_angle_and_distance(self):
        image = rgb(np.tile([0, 255, 0, 255], (4, 1)))
        stats = extract_glcm(image).reshape(2, 4, 5)
        expected_alternating = [225, 1 / 226, np.sqrt(0.5), -1, 1]
        expected_same = [0, 1, np.sqrt(0.5), 1, 1]
        np.testing.assert_allclose(stats[0, 0], expected_alternating, atol=1e-7)
        np.testing.assert_allclose(stats[0, 2], expected_same, atol=1e-7)
        np.testing.assert_allclose(stats[1, 0], expected_same, atol=1e-7)

    def test_diagonal_offsets_are_distinct(self):
        image = rgb(np.eye(4, dtype=np.uint8) * 255)
        contrast = extract_glcm(image).reshape(2, 4, 5)[0, :, 0]
        self.assertAlmostEqual(contrast[1], 100.0)
        self.assertAlmostEqual(contrast[3], 0.0)


class TextureInputTests(unittest.TestCase):
    def test_baseline_sizes_and_signed_z_scores(self):
        rng = np.random.default_rng(42)
        for size in (64, 96, 128):
            image = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
            normalized = normalise_intensity(image)
            self.assertLess(normalized.min(), 0)
            for prepared in (image, normalized):
                for extract, width in ((extract_lbp, 50), (extract_glcm, 40)):
                    with self.subTest(size=size, dtype=prepared.dtype, extract=extract.__name__):
                        features = extract(prepared)
                        self.assertEqual(features.shape, (width,))
                        self.assertEqual(features.dtype, np.float32)
                        self.assertTrue(np.isfinite(features).all())
            np.testing.assert_allclose(extract_lbp(image), extract_lbp(normalized), atol=1e-7)

    def test_invalid_image_contract(self):
        invalid = (np.zeros((3, 3), dtype=np.uint8), np.ones((4, 4, 3), dtype=np.float64),
                   np.full((4, 4, 3), np.nan, dtype=np.float32), np.zeros((2, 4, 3), dtype=np.uint8))
        for image in invalid:
            for extract in (extract_lbp, extract_glcm):
                with self.subTest(dtype=image.dtype, shape=image.shape, extract=extract.__name__):
                    with self.assertRaises(ValueError):
                        extract(image)
