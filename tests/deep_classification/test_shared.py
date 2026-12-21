import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import TensorDataset

from src.deep_classification.shared.config import Hyperparameters, Protocol, TrainingConfig
from src.deep_classification.shared.data import PetClassificationDataset
from src.deep_classification.shared.search import INITIAL_GRID, run_initial_search, run_winner_search
from src.deep_classification.shared.trainer import train_model
from src.deep_classification.shared.transforms import val_transform
from src.deep_classification.shared.utils import make_loader


class ConstantClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor([2.0, 0.0]))

    def forward(self, images):
        return self.bias.expand(images.size(0), -1)


def loaders(config):
    samples = TensorDataset(torch.zeros(4, 3, 8, 8), torch.zeros(4, dtype=torch.long))
    return (make_loader(samples, config.hyperparameters.batch_size, True, 42),
            make_loader(samples, config.hyperparameters.batch_size, False, 42))


class SharedTrainingTests(unittest.TestCase):
    def test_default_patience_is_seven(self):
        self.assertEqual(Protocol().patience, 7)

    def test_manifest_interface_is_train_val_only(self):
        with self.assertRaisesRegex(ValueError, "train and val"):
            PetClassificationDataset("test", "data/raw", "data/manifests", val_transform())
        for split, expected in (("train", 2944), ("val", 736)):
            dataset = PetClassificationDataset(split, "data/raw", "data/manifests", val_transform())
            self.assertEqual(len(dataset), expected)
            image, label = dataset[0]
            self.assertEqual(tuple(image.shape), (3, 224, 224))
            self.assertIn(label, range(37))
            self.assertTrue(torch.equal(image, dataset[0][0]))

    def test_checkpoint_history_and_accuracy_tie_stopping(self):
        with tempfile.TemporaryDirectory() as temp:
            config = TrainingConfig("tiny", Path(temp) / "trial",
                                    protocol=Protocol(num_classes=2, input_size=8, epochs=6, patience=2),
                                    hyperparameters=Hyperparameters(batch_size=2))
            model = ConstantClassifier()
            summary = train_model(model, *loaders(config), config)
            self.assertEqual(summary["best_epoch"], 1)
            self.assertEqual(summary["completed_epochs"], 3)
            self.assertTrue(summary["early_stopped"])
            self.assertEqual(summary["best_val_accuracy"], 1.0)
            checkpoint = torch.load(config.output_dir / "best_model.pt", weights_only=True)
            self.assertIn("state_dict", checkpoint)
            self.assertEqual(checkpoint["best_epoch"], 1)
            self.assertTrue(torch.equal(model.bias, checkpoint["state_dict"]["bias"]))
            with (config.output_dir / "history.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertGreater(float(rows[0]["lr"]), float(rows[1]["lr"]))
            with self.assertRaises(FileExistsError):
                train_model(ConstantClassifier(), *loaders(config), config)

    def test_initial_grid_order_and_tie_winner(self):
        self.assertEqual(len(INITIAL_GRID), 8)
        self.assertEqual(INITIAL_GRID[0], (1e-4, 1e-2, "last_stage"))
        self.assertEqual(INITIAL_GRID[-1], (3e-5, 1e-3, "full"))
        with tempfile.TemporaryDirectory() as temp:
            config = TrainingConfig("tiny", Path(temp) / "search",
                                    protocol=Protocol(num_classes=2, input_size=8, epochs=1),
                                    hyperparameters=Hyperparameters(batch_size=2))
            result = run_initial_search(lambda _: ConstantClassifier(), loaders, config)
            self.assertEqual(len(result["trials"]), 8)
            self.assertEqual(result["winner"]["trial_id"], "trial_01")
            self.assertTrue(all(row["completion_status"] == "completed" for row in result["trials"]))
            self.assertTrue((config.output_dir / "search_results.csv").is_file())
            self.assertTrue((config.output_dir / "best_trial.json").is_file())

    def test_failed_trial_is_logged_and_cannot_win(self):
        with tempfile.TemporaryDirectory() as temp:
            config = TrainingConfig("tiny", Path(temp) / "search",
                                    protocol=Protocol(num_classes=2, input_size=8, epochs=1),
                                    hyperparameters=Hyperparameters(batch_size=2))

            def model_factory(trial):
                if trial.trial_id == "trial_01":
                    raise RuntimeError("fixture failure")
                return ConstantClassifier()

            result = run_initial_search(model_factory, loaders, config)
            self.assertEqual(result["trials"][0]["completion_status"], "failed")
            self.assertEqual(result["winner"]["trial_id"], "trial_02")
            self.assertTrue((config.output_dir / "trial_01" / "summary.json").is_file())

    def test_winner_search_persists_a_unique_five_field_plan_and_results(self):
        with tempfile.TemporaryDirectory() as temp:
            config = TrainingConfig("tiny", Path(temp) / "search",
                                    protocol=Protocol(num_classes=2, input_size=8, epochs=1))
            result = run_winner_search(lambda _: ConstantClassifier(), loaders, config)
            root = config.output_dir
            plan = json.loads((root / "trial_plan.json").read_text())
            with (root / "search_results.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            fields = tuple(plan["space"])
            settings = {tuple(float(row[field]) for field in fields) for row in rows}
            self.assertEqual(len(fields), 5)
            self.assertEqual(len(rows), 12)
            self.assertEqual(len(settings), 12)
            self.assertNotIn(tuple(plan["excluded_initial_winner"][field] for field in fields), settings)
            self.assertTrue(all(len({row[field] for row in rows}) > 1 for field in fields))
            for row, trial in zip(rows, plan["trials"]):
                self.assertEqual(row["completion_status"], "completed")
                self.assertEqual(row["trial_id"], trial["trial_id"])
                self.assertEqual(row["freeze_mode"], "full")
                self.assertEqual(row["batch_size"], "32")
                for field in fields:
                    self.assertEqual(float(row[field]), trial["hyperparameters"][field])
            self.assertEqual(result["winner"]["trial_id"], "trial_01")


if __name__ == "__main__":
    unittest.main()
