"""Model structure checks. Builds without downloading weights."""
import unittest

import torch
from torchvision.ops.misc import FrozenBatchNorm2d

from src.instance.model import build_model, count_parameters


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(pretrained=False)

    def test_two_class_heads(self):
        heads = self.model.roi_heads
        self.assertEqual(heads.box_predictor.cls_score.out_features, 2)
        self.assertEqual(heads.box_predictor.bbox_pred.out_features, 2 * 4)
        self.assertEqual(heads.mask_predictor.mask_fcn_logits.out_channels, 2)

    def test_reload_architecture_matches_training(self):
        # no trainable BatchNorm anywhere, even without pretrained weights
        norms = [m for m in self.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        self.assertEqual(norms, [])
        frozen = [m for m in self.model.modules() if isinstance(m, FrozenBatchNorm2d)]
        self.assertTrue(frozen)
        self.assertTrue(all(m.eps == 0.0 for m in frozen))

    def test_frozen_layers(self):
        body = self.model.backbone.body
        for name in ("conv1", "layer1"):
            self.assertFalse(any(p.requires_grad for p in getattr(body, name).parameters()), name)
        for name in ("layer2", "layer3", "layer4"):
            self.assertTrue(all(p.requires_grad for p in getattr(body, name).parameters()), name)
        counts = count_parameters(self.model)
        self.assertEqual(counts["total"], counts["trainable"] + counts["frozen"])


if __name__ == "__main__":
    unittest.main()
