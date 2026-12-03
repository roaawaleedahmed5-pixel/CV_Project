"""Fast tests of the Swin wrapper and manifest-aligned export."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torchvision.models import Swin_T_Weights

from src.descriptors.backbone.backbone_descriptor import SwinBackbone
from src.descriptors.backbone.extract_backbone_features import export_features, feature_dictionary, validate_package


class FakeSwin(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(768))
        self.head = torch.nn.Linear(768, 1000)

    def forward(self, x):
        embedding = x.mean(dim=(1, 2, 3))[:, None] * self.scale
        return self.head(embedding)


class TestBackboneDescriptor(unittest.TestCase):
    def setUp(self):
        self.patcher = patch("src.descriptors.backbone.backbone_descriptor.swin_t", return_value=FakeSwin())
        self.model_factory = self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.extractor = SwinBackbone("cpu")

    def test_frozen_shapes_repeatability_and_batch_agreement(self):
        self.assertTrue(self.extractor.model.training is False)
        self.assertTrue(all(not p.requires_grad for p in self.extractor.model.parameters()))
        self.assertEqual(self.extractor.original_parameter_count - self.extractor.classifier_parameter_count,
                         self.extractor.backbone_parameter_count)
        self.assertEqual(type(self.extractor.model.head), torch.nn.Identity)
        self.model_factory.assert_called_once_with(weights=Swin_T_Weights.IMAGENET1K_V1)
        rgb = np.random.default_rng(42).integers(0, 256, (50, 65, 3), dtype=np.uint8)
        other = np.full((65, 50, 3), 125, dtype=np.uint8)
        original = rgb.copy()
        prepared = self.extractor.prepare_image(rgb)
        self.assertEqual((prepared.shape, prepared.dtype), ((3, 224, 224), torch.float32))
        first = self.extractor.extract_image(rgb)
        batch, times = self.extractor.extract_batch([rgb, other])
        self.assertEqual((batch.shape, batch.dtype), ((2, 768), np.float32))
        self.assertTrue(np.isfinite(batch).all())
        np.testing.assert_allclose(first, batch[0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(first, self.extractor.extract_image(rgb), rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(rgb, original)
        self.assertGreaterEqual(times["total_seconds"], times["inference_seconds"])

    def test_invalid_inputs(self):
        for bad in [np.zeros((3, 3), dtype=np.uint8), np.zeros((0, 3, 3), dtype=np.uint8),
                    np.zeros((3, 3, 4), dtype=np.uint8), np.zeros((3, 3, 3), dtype=np.float32)]:
            with self.assertRaises(ValueError):
                self.extractor.prepare_image(bad)
        with self.assertRaises(ValueError):
            self.extractor.extract_batch([])
        with self.assertRaises(ValueError):
            self.extractor.forward_prepared(torch.zeros((1, 3, 128, 128)))
        with self.assertRaises(ValueError):
            SwinBackbone("invalid")

    def test_package_alignment_and_dictionary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            (raw / "images").mkdir(parents=True)
            (raw / "annotations").mkdir()
            ids = ["Abyssinian_1", "Bengal_1"]
            labels = np.asarray([0, 4], dtype=np.int64)
            for image_id in ids:
                Image.fromarray(np.full((30, 40, 3), 90, dtype=np.uint8)).save(raw / "images" / f"{image_id}.jpg")
            rows = [{"image_id": image_id, "image_relative_path": f"images/{image_id}.jpg"} for image_id in ids]
            output = root / "features" / "swin_t_224_smoke"
            with patch("src.descriptors.backbone.extract_backbone_features.manifest_rows", return_value=(rows, ids, labels)):
                report = export_features(raw, root, output, batch_size=2, smoke=True, extractor=self.extractor)
            self.assertEqual(report["splits"]["train"]["feature_shape"], [2, 768])
            self.assertEqual(validate_package(output, "train", ids, labels)["images"], 2)
            self.assertEqual(len(feature_dictionary(self.extractor.preparation_settings)), 768)
            with self.assertRaises(FileExistsError):
                export_features(raw, root, output, smoke=True, extractor=self.extractor)
            np.save(output / "train_labels.npy", np.asarray([4, 0], dtype=np.int64))
            with self.assertRaisesRegex(ValueError, "validation"):
                validate_package(output, "train", ids, labels)


if __name__ == "__main__":
    unittest.main()
