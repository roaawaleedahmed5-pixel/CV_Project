import unittest

import numpy as np

from src.classifiers.evaluate_1nn import evaluate_1nn


class Evaluate1NNTests(unittest.TestCase):
    def test_train_scaling_changes_nearest_neighbour(self):
        train = [[0, 0], [100, 1], [200, 0]]
        val = [[90, 0], [100, 1], [10000, 1]]
        accuracy, predictions = evaluate_1nn(train, [0, 1, 2], val, [0, 1, 2])
        np.testing.assert_array_equal(predictions, [0, 1, 2])
        self.assertEqual(accuracy, 1.0)

    def test_constant_column_and_tie_use_first_training_row(self):
        accuracy, predictions = evaluate_1nn(
            [[0, 0.1], [2, 0.1]], [7, 3], [[1, 5], [2, 5]], [7, 7]
        )
        np.testing.assert_array_equal(predictions, [7, 3])
        self.assertEqual(accuracy, 0.5)

    def test_rejects_invalid_features_and_labels(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            evaluate_1nn([[0]], [0], [[np.nan]], [0])
        with self.assertRaisesRegex(ValueError, "one label"):
            evaluate_1nn([[0]], [], [[1]], [0])
