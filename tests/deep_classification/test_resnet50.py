import unittest
from unittest.mock import patch

import torch
from torchvision.models import ResNet50_Weights, resnet50

from src.deep_classification.models.resnet50 import build_resnet50


class ResNet50Tests(unittest.TestCase):
    def test_freezing_and_batchnorm(self):
        for mode in ("head_only", "last_stage", "full"):
            with self.subTest(mode=mode):
                model = build_resnet50(freeze_mode=mode, pretrained=False)
                net = model.model
                for stage in (net.conv1, net.bn1, net.layer1, net.layer2, net.layer3):
                    self.assertTrue(all(p.requires_grad == (mode == "full")
                                        for p in stage.parameters()))
                self.assertTrue(all(p.requires_grad == (mode != "head_only")
                                    for p in net.layer4.parameters()))
                self.assertTrue(all(p.requires_grad for p in net.fc.parameters()))
                model.train()
                model.set_frozen_stages_eval()
                self.assertEqual(net.bn1.training, mode == "full")
                self.assertEqual(net.layer4.training, mode != "head_only")
                self.assertTrue(net.fc.training)

    def test_logits_and_reconstruction(self):
        model = build_resnet50(dropout=0.2, pretrained=False).eval()
        restored = build_resnet50(dropout=0.2, pretrained=False).eval()
        restored.load_state_dict(model.state_dict())
        images = torch.randn(2, 3, 224, 224)
        with torch.inference_mode():
            logits = model(images)
            self.assertEqual(tuple(logits.shape), (2, 37))
            torch.testing.assert_close(logits, restored(images))

    def test_pretrained_weight_selection(self):
        with patch("src.deep_classification.models.resnet50.resnet50",
                   return_value=resnet50(weights=None)) as factory:
            build_resnet50()
            factory.assert_called_once_with(weights=ResNet50_Weights.IMAGENET1K_V2)

    def test_invalid_configuration(self):
        for kwargs in ({"num_classes": 1}, {"freeze_mode": "invalid"}, {"dropout": 1.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_resnet50(pretrained=False, **kwargs)


if __name__ == "__main__":
    unittest.main()
