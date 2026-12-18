import unittest

from unittest.mock import patch

import torch
from torch import nn

from src.deep_classification.models.swin_tiny import build_swin_tiny


class FakeSwin(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*(Scale() for _ in range(8)))
        self.norm = nn.LayerNorm(768)
        self.head = nn.Linear(768, 1000)

    def forward(self, x):
        for stage in self.features:
            x = stage(x)
        return self.head(self.norm(x))


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(768))

    def forward(self, x):
        return x * self.weight


class SwinFreezeTests(unittest.TestCase):
    def test_freeze_modes_and_frozen_eval(self):
        for mode in ("head_only", "last_stage", "full"):
            with self.subTest(mode=mode), patch("src.deep_classification.models.swin_tiny.swin_t",
                                                return_value=FakeSwin()):
                model = build_swin_tiny(37, mode, 0.2)
                self.assertEqual(tuple(model(torch.zeros(2, 768)).shape), (2, 37))
                self.assertTrue(all(p.requires_grad for p in model.model.head.parameters()))
                expected = mode == "full"
                self.assertTrue(all(p.requires_grad == expected
                                    for p in model.model.features[0].parameters()))
                self.assertTrue(all(p.requires_grad == (mode != "head_only")
                                    for p in model.model.features[7].parameters()))
                model.train()
                model.set_frozen_stages_eval()
                self.assertEqual(model.model.features[0].training, mode == "full")
                self.assertEqual(model.model.features[7].training, mode != "head_only")


if __name__ == "__main__":
    unittest.main()
