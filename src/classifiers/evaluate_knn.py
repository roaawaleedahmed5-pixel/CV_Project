"""NumPy nearest-neighbour voting and validation search."""

import numpy as np

from src.classifiers.evaluate_1nn import standardize_splits

NEIGHBOUR_COUNTS = (3, 5, 9, 15)
DISTANCES = ("euclidean", "cosine")


def _rank_neighbours(train, queries, distance, count):
    if distance == "euclidean":
        # Query norms are constant within each row, so they cannot affect rank.
        scores = np.einsum("ij,ij->i", train, train) - 2 * (queries @ train.T)
    elif distance == "cosine":
        train_norm = np.linalg.norm(train, axis=1)
        query_norm = np.linalg.norm(queries, axis=1)
        denominators = query_norm[:, None] * train_norm
        scores = queries @ train.T
        np.divide(scores, denominators, out=scores, where=denominators != 0)
        np.clip(scores, -1, 1, out=scores)
        # Two zero vectors are identical. A zero/nonzero pair has similarity 0.
        scores[np.ix_(query_norm == 0, train_norm == 0)] = 1
        scores *= -1
    else:
        raise ValueError(f"Unsupported distance: {distance}")
    # Exact distance ties follow the TRAIN row order.
    return np.argsort(scores, axis=1, kind="stable")[:, :count].copy()


def _vote(neighbours, train_labels):
    predictions = np.empty(len(neighbours), dtype=train_labels.dtype)
    for index, row in enumerate(train_labels[neighbours]):
        classes, inverse, counts = np.unique(row, return_inverse=True, return_counts=True)
        # argmax chooses the closest example among the tied top classes.
        predictions[index] = classes[inverse[np.argmax(counts[inverse])]]
    return predictions


def evaluate_knn(X_train, y_train, X_val, y_val, k, distance):
    """Return accuracy and ordered predictions with uniform voting."""
    train, labels, val, expected = standardize_splits(X_train, y_train, X_val, y_val)
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(train):
        raise ValueError("K must be a positive integer within TRAIN size.")
    predictions = _vote(_rank_neighbours(train, val, distance, k), labels)
    return float(np.mean(predictions == expected)), predictions


def validation_grid(X_train, y_train, X_val, y_val):
    """Yield (distance, K, accuracy, predictions), including Euclidean 1-NN."""
    train, labels, val, expected = standardize_splits(X_train, y_train, X_val, y_val)
    if len(train) < max(NEIGHBOUR_COUNTS):
        raise ValueError("TRAIN needs at least 15 rows for the validation grid.")
    for distance in DISTANCES:
        neighbours = _rank_neighbours(train, val, distance, max(NEIGHBOUR_COUNTS))
        counts = (1, *NEIGHBOUR_COUNTS) if distance == "euclidean" else NEIGHBOUR_COUNTS
        for k in counts:
            predictions = _vote(neighbours[:, :k], labels)
            yield distance, k, float(np.mean(predictions == expected)), predictions
