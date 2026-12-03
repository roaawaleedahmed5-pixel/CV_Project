"""Check frozen C21/C07-to-HOG connections and saved package alignment."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data_loader import load_rgb
from src.descriptors.hog.export_final_gradient import export_final_gradient, validate_saved
from src.descriptors.hog.extract_gradient_features import manifest_rows
from src.descriptors.hog.hog_descriptor import hog_and_pooled
from src.preprocessing.baseline import baseline_preprocessing
from src.preprocessing.final import prepare_c07, prepare_c21


ROOT = Path(__file__).resolve().parents[1]


class TestFinalGradientExport(unittest.TestCase):
    def test_c07_hog_connection(self):
        raw_root = ROOT / "data" / "raw"
        if not (raw_root / "images").is_dir():
            self.skipTest("Original Oxford-IIIT Pet photographs unavailable")
        rows, _, _ = manifest_rows("train", limit=1)
        original = load_rgb(raw_root / rows[0]["image_relative_path"])
        before = original.copy()
        prepared = prepare_c07(original)
        np.testing.assert_array_equal(prepared, baseline_preprocessing(original, size=96))
        hog, pooled = hog_and_pooled(prepared)
        self.assertEqual((prepared.shape, prepared.dtype), ((96, 96, 3), np.uint8))
        self.assertEqual((hog.shape, pooled.shape), ((4356,), (36,)))
        np.testing.assert_array_equal(original, before)

    def test_c21_hog_connection(self):
        raw_root = ROOT / "data" / "raw"
        if not (raw_root / "images").is_dir():
            self.skipTest("Original Oxford-IIIT Pet photographs unavailable")
        rows, _, _ = manifest_rows("train", limit=1)
        original = load_rgb(raw_root / rows[0]["image_relative_path"])
        before = original.copy()
        prepared = prepare_c21(original)
        hog, pooled = hog_and_pooled(prepared)
        self.assertEqual((prepared.shape, prepared.dtype), ((64, 64, 3), np.uint8))
        self.assertEqual((hog.shape, pooled.shape), ((1764,), (36,)))
        np.testing.assert_array_equal(original, before)

    def test_smoke_packages_and_manifest_alignment(self):
        raw_root = ROOT / "data" / "raw"
        if not (raw_root / "images").is_dir():
            self.skipTest("Original Oxford-IIIT Pet photographs unavailable")
        with tempfile.TemporaryDirectory() as temporary:
            feature_root = Path(temporary) / "features"
            export_final_gradient(raw_root, feature_root, smoke=True)
            for method, width in (("hog", 1764), ("pooled_hog", 36)):
                folder = feature_root / method / "final_C21_smoke"
                config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(config["preprocessing"]["id"], "C21")
                self.assertEqual(config["preprocessing"]["steps"], [{"operation": "median", "kernel_size": 3}])
                self.assertFalse((folder / "test_features.npy").exists())
                dictionary = json.loads((folder / "feature_dictionary.json").read_text(encoding="utf-8"))
                self.assertEqual((len(dictionary), dictionary[0]["preprocessing"]["id"]), (width, "C21"))
                for split in ("train", "val"):
                    _, ids, labels = manifest_rows(split, limit=10)
                    self.assertEqual(validate_saved(folder, split, ids, labels, width)["shape"], [10, width])
                    with self.assertRaises(ValueError):
                        validate_saved(folder, split, list(reversed(ids)), labels, width)
            with self.assertRaises(FileExistsError):
                export_final_gradient(raw_root, feature_root, smoke=True)

    def test_c07_smoke_packages(self):
        raw_root = ROOT / "data" / "raw"
        if not (raw_root / "images").is_dir():
            self.skipTest("Original Oxford-IIIT Pet photographs unavailable")
        with tempfile.TemporaryDirectory() as temporary:
            feature_root = Path(temporary) / "features"
            export_final_gradient(raw_root, feature_root, config_id="C07", smoke=True)
            for method, width in (("hog", 4356), ("pooled_hog", 36)):
                folder = feature_root / method / "final_C07_smoke"
                config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(config["preprocessing"]["id"], "C07")
                self.assertEqual(config["preprocessing"]["steps"], [])
                self.assertIsNone(config["preprocessing"]["median_padding"])
                self.assertFalse((folder / "test_features.npy").exists())
                for split in ("train", "val"):
                    _, ids, labels = manifest_rows(split, limit=10)
                    self.assertEqual(validate_saved(folder, split, ids, labels, width)["shape"], [10, width])
            with self.assertRaises(FileExistsError):
                export_final_gradient(raw_root, feature_root, config_id="C07", smoke=True)


if __name__ == "__main__":
    unittest.main()
