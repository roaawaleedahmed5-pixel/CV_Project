import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

import torch
from torch import nn

from src.deep_classification.models.convnext_tiny import build_convnext_tiny, main
from src.deep_classification.shared.search import INITIAL_GRID


class FakeConvNeXt(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*(nn.Linear(4, 4) for _ in range(8)))
        self.classifier = nn.Sequential(nn.LayerNorm(4), nn.Flatten(), nn.Linear(4, 1000))

    def forward(self, images):
        return self.classifier(self.features(images))


class ConvNeXtTests(unittest.TestCase):
    def test_require_cuda_exits_before_training_on_cpu(self):
        with patch("sys.argv", ["convnext_tiny", "--smoke", "--require-cuda"]), \
             patch("src.deep_classification.models.convnext_tiny.choose_device",
                   return_value=torch.device("cpu")), \
             patch("src.deep_classification.models.convnext_tiny.train_model") as train, \
             redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("CUDA is unavailable", stderr.getvalue())
        train.assert_not_called()

    def test_trainable_stages_and_frozen_eval(self):
        for mode, first_trainable_stage in (("head_only", 8), ("last_stage", 6), ("full", 0)):
            with self.subTest(mode=mode):
                backbone = FakeConvNeXt()
                normalization = backbone.classifier[0]
                with patch("src.deep_classification.models.convnext_tiny.convnext_tiny",
                           return_value=backbone) as factory:
                    model = build_convnext_tiny(freeze_mode=mode, dropout=0.2, pretrained=False)
                factory.assert_called_once_with(weights=None)
                model.train()
                model.set_frozen_stages_eval()
                self.assertIs(model.model.classifier[0], normalization)
                self.assertEqual(model(torch.zeros(2, 4)).shape, (2, 37))
                self.assertTrue(all(p.requires_grad for p in model.model.classifier.parameters()))
                for index, stage in enumerate(model.model.features):
                    trainable = index >= first_trainable_stage
                    self.assertEqual(stage.training, trainable)
                    self.assertTrue(all(p.requires_grad == trainable for p in stage.parameters()))

    def test_grid_uses_shared_protocol(self):
        with patch("sys.argv", ["convnext_tiny", "--grid"]),              patch("src.deep_classification.models.convnext_tiny.run_initial_search",
                   return_value={"winner": {"trial_id": "trial_01"}}) as search,              patch("builtins.print"):
            main()
        config = search.call_args.args[2]
        self.assertEqual(config.model_name, "convnext_tiny")
        self.assertEqual(config.protocol.epochs, 12)
        self.assertEqual(config.protocol.patience, 7)
        self.assertEqual(config.hyperparameters.batch_size, 32)
        self.assertEqual(config.output_dir.name, "initial_search")
        self.assertEqual(search.call_args.kwargs, {})
        self.assertEqual(len(INITIAL_GRID), 8)


if __name__ == "__main__":
    unittest.main()
