"""Numerical BoVW checks plus a small real-image SIFT check."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.descriptors.bovw.bovw_descriptor import (encode_histogram, extract_sift, fit_vocabulary,
                                 nearest_words, prepare_image, sample_descriptors)
from src.data_loader import load_rgb
from src.descriptors.bovw.extract_bovw_features import feature_dictionary, manifest_rows, validate_package


def vectors(values):
    result = np.zeros((len(values), 128), dtype=np.float32)
    result[:, 0] = values
    return result


class TestBoVW(unittest.TestCase):
    def test_nearest_counts_ties_l1_and_no_mutation(self):
        centres = vectors([0, 2, 10, 100])
        descriptors = vectors([0, 1, 1.8, 10, 2])
        before = descriptors.copy()
        np.testing.assert_array_equal(nearest_words(descriptors, centres, chunk_size=2), [0, 0, 1, 2, 1])
        histogram = encode_histogram(descriptors, centres)
        self.assertEqual((histogram.shape, histogram.dtype), ((4,), np.float32))
        np.testing.assert_allclose(histogram, [0.4, 0.4, 0.2, 0.0], atol=1e-7)
        self.assertEqual(float(histogram.sum()), 1.0)
        self.assertTrue(np.isfinite(histogram).all() and np.all(histogram >= 0))
        np.testing.assert_array_equal(descriptors, before)
        np.testing.assert_array_equal(centres, vectors([0, 2, 10, 100]))
        # A second dimension changes Euclidean proximity, even if first coordinates match.
        two_d_centres = vectors([0, 0])
        two_d_centres[1, 1] = 5
        two_d_query = vectors([0])
        two_d_query[0, 1] = 4
        self.assertEqual(int(nearest_words(two_d_query, two_d_centres)[0]), 1)

    def test_empty_invalid_and_saved_centres(self):
        centres = vectors([0, 2, 4])
        empty = encode_histogram(vectors([]), centres)
        np.testing.assert_array_equal(empty, [0, 0, 0])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "vocabulary.npy"
            np.save(path, centres)
            reloaded = np.load(path, allow_pickle=False)
            np.testing.assert_array_equal(encode_histogram(vectors([1, 3]), centres),
                                          encode_histogram(vectors([1, 3]), reloaded))
        for invalid in (np.zeros((2, 127), dtype=np.float32),
                        np.full((1, 128), np.nan, dtype=np.float32)):
            with self.assertRaises(ValueError):
                encode_histogram(invalid, centres)
        with self.assertRaises(ValueError):
            fit_vocabulary(vectors([0, 1]), 3)
        with self.assertRaises(ValueError):
            nearest_words(vectors([0]), vectors([]))

    def test_sampling_fitting_and_package_alignment(self):
        samples = vectors(np.arange(20))
        first = sample_descriptors(samples, 8, np.random.default_rng(42))
        second = sample_descriptors(samples, 8, np.random.default_rng(42))
        np.testing.assert_array_equal(first, second)
        centres = fit_vocabulary(samples, 3, attempts=1, max_iterations=5)
        self.assertEqual((centres.shape, centres.dtype), ((3, 128), np.float32))
        self.assertEqual(len(feature_dictionary(3)), 3)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.save(root / "vocabulary.npy", centres)
            np.save(root / "train_features.npy", np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))
            np.save(root / "train_labels.npy", np.array([1, 2], dtype=np.int64))
            np.save(root / "train_ids.npy", np.array(["a", "b"], dtype=np.str_))
            self.assertTrue(validate_package(root, "train", ["a", "b"], np.array([1, 2], dtype=np.int64), 3)
                            ["manifest_alignment_checked"])
            with self.assertRaises(ValueError):
                validate_package(root, "train", ["b", "a"], np.array([1, 2], dtype=np.int64), 3)

    def test_real_train_photo_sift(self):
        root = Path(__file__).resolve().parents[1]
        raw = root / "data" / "raw"
        if not (raw / "images").is_dir():
            self.skipTest("Local original Oxford-IIIT Pet photos unavailable")
        rows, _, _ = manifest_rows(root / "data" / "manifests", "train", smoke=True)
        rgb = load_rgb(raw / rows[0]["image_relative_path"])
        rgb_before = rgb.copy()
        gray = prepare_image(rgb)
        self.assertEqual((gray.shape, gray.dtype), ((224, 224), np.uint8))
        keypoints, descriptors = extract_sift(gray)
        self.assertEqual((len(keypoints), descriptors.shape[1], descriptors.dtype),
                         (len(descriptors), 128, np.float32))
        self.assertGreater(len(keypoints), 0)
        self.assertTrue(np.isfinite(descriptors).all())
        np.testing.assert_array_equal(rgb, rgb_before)
        hist = encode_histogram(descriptors, descriptors[:3].copy())
        self.assertAlmostEqual(float(hist.sum()), 1, places=6)


if __name__ == "__main__":
    unittest.main()
