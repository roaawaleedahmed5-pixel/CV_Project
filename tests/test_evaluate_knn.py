import unittest

import numpy as np

from src.classifiers.evaluate_knn import evaluate_knn, validation_grid


class EvaluateKNNTests(unittest.TestCase):
    def test_vote_tie_uses_closest_tied_class(self):
        accuracy, predictions = evaluate_knn(
            [[0], [1], [2], [3], [4]], [9, 4, 2, 2, 4],
            [[0]], [4], 5, "euclidean",
        )
        np.testing.assert_array_equal(predictions, [4])
        self.assertEqual(accuracy, 1.0)

    def test_cosine_zero_vector_prefers_zero_neighbour(self):
        accuracy, predictions = evaluate_knn(
            [[-2], [0], [2]], [1, 2, 3], [[0], [1], [-1]], [2, 3, 1],
            1, "cosine",
        )
        np.testing.assert_array_equal(predictions, [2, 3, 1])
        self.assertEqual(accuracy, 1.0)

    def test_grid_includes_all_required_settings(self):
        train = np.arange(15).reshape(-1, 1)
        labels = np.arange(15)
        trials = list(validation_grid(train, labels, [[0]], [0]))
        self.assertEqual(
            [(distance, k) for distance, k, _, _ in trials],
            [("euclidean", 1)]
            + [(distance, k) for distance in ("euclidean", "cosine") for k in (3, 5, 9, 15)],
        )
