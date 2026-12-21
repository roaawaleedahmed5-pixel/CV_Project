import numpy as np

from .data import CLASSES


def confusion(y, pred):
    if y.shape != pred.shape or min(y.min(), pred.min()) < 0 or max(y.max(), pred.max()) > 2:
        raise ValueError("Expected aligned three-class masks")
    return np.bincount((3*y + pred).ravel(), minlength=9).reshape(3, 3)


def scores(matrix):
    """Rows are targets. Pool counts across images before taking ratios."""
    hits = np.diag(matrix)
    union = matrix.sum(0) + matrix.sum(1) - hits
    if np.any(union == 0):
        raise ValueError("Missing class in entire split")
    iou = hits / union
    return dict(mean_iou=float(iou.mean()), pixel_accuracy=float(hits.sum()/matrix.sum()),
                **{f"{k}_iou": float(v) for k, v in zip(CLASSES, iou)})
