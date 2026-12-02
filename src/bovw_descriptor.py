"""Small, reusable SIFT and bag-of-visual-words operations.

The caller owns dataset traversal. All fitting samples must come from TRAIN.
"""

import cv2
import numpy as np

from src.preprocessing.resize import resize_rgb


PREPARATION = {
    "input": "original RGB uint8 from src.data_loader.load_rgb",
    "resize": [224, 224], "interpolation": "bicubic", "aspect_ratio_policy": "stretch",
    "grayscale": "cv2.COLOR_RGB2GRAY", "filter": None,
    "contrast_enhancement": None, "intensity_normalisation": None,
}
SIFT_PARAMETERS = {
    "nfeatures": 0, "nOctaveLayers": 3, "contrastThreshold": 0.04,
    "edgeThreshold": 10, "sigma": 1.6,
}


def prepare_image(rgb: np.ndarray) -> np.ndarray:
    """Bicubic-stretch original RGB pixels once, then convert RGB to gray."""
    resized = resize_rgb(rgb, 224, 224, interpolation="bicubic", aspect_ratio_policy="stretch")
    return cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)


def extract_sift(gray: np.ndarray, sift=None) -> tuple[list, np.ndarray]:
    """Return all normal SIFT keypoints and a finite float32 (N, 128) matrix."""
    if not isinstance(gray, np.ndarray) or gray.dtype != np.uint8 or gray.ndim != 2 or 0 in gray.shape:
        raise ValueError("gray must be a nonempty 2D uint8 array")
    sift = sift if sift is not None else cv2.SIFT_create(**SIFT_PARAMETERS)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        descriptors = np.empty((0, 128), dtype=np.float32)
    descriptors = np.asarray(descriptors, dtype=np.float32)
    _check_descriptors(descriptors)
    if len(keypoints) != len(descriptors):
        raise ValueError("SIFT keypoint and descriptor counts differ")
    return keypoints, descriptors


def _check_descriptors(descriptors: np.ndarray) -> None:
    if not isinstance(descriptors, np.ndarray) or descriptors.ndim != 2 or descriptors.shape[1] != 128:
        raise ValueError("descriptors must have shape (N, 128)")
    if not np.issubdtype(descriptors.dtype, np.floating) or not np.isfinite(descriptors).all():
        raise ValueError("descriptors must contain finite floating-point values")


def sample_descriptors(descriptors: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    """Sample at most limit local descriptors from one TRAIN image."""
    _check_descriptors(descriptors)
    if limit < 1:
        raise ValueError("limit must be positive")
    if len(descriptors) <= limit:
        return np.array(descriptors, dtype=np.float32, copy=True)
    indices = rng.choice(len(descriptors), size=limit, replace=False)
    return np.asarray(descriptors[indices], dtype=np.float32)


def fit_vocabulary(samples: np.ndarray, words: int, *, seed: int = 42,
                   max_iterations: int = 20, attempts: int = 2) -> np.ndarray:
    """Fit ordinary OpenCV k-means with k-means++ to TRAIN samples only."""
    _check_descriptors(samples)
    if words < 1 or len(samples) < words:
        raise ValueError("insufficient fitting samples for requested vocabulary size")
    if max_iterations < 1 or attempts < 1:
        raise ValueError("max_iterations and attempts must be positive")
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, max_iterations, 0.1)
    _, _, centres = cv2.kmeans(np.ascontiguousarray(samples, dtype=np.float32), words, None,
                              criteria, attempts, cv2.KMEANS_PP_CENTERS)
    centres = np.asarray(centres, dtype=np.float32)
    if centres.shape != (words, 128) or not np.isfinite(centres).all():
        raise ValueError("k-means returned invalid centres")
    return centres


def nearest_words(descriptors: np.ndarray, centres: np.ndarray, *, chunk_size: int = 1024) -> np.ndarray:
    """Assign Euclidean nearest centres in chunks; first index wins exact ties."""
    _check_descriptors(descriptors)
    _check_descriptors(centres)
    if not len(centres) or chunk_size < 1:
        raise ValueError("centres and chunk_size must be nonempty/positive")
    # Float64 products preserve useful precision without an N x K x 128 tensor.
    c = centres.astype(np.float64)
    centre_norms = np.einsum("ij,ij->i", c, c)
    assigned = np.empty(len(descriptors), dtype=np.int32)
    for start in range(0, len(descriptors), chunk_size):
        d = descriptors[start:start + chunk_size].astype(np.float64)
        squared = np.einsum("ij,ij->i", d, d)[:, None] + centre_norms[None, :] - 2 * (d @ c.T)
        assigned[start:start + len(d)] = np.argmin(squared, axis=1)
    return assigned


def encode_histogram(descriptors: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Use every descriptor; return L1 proportions or all zeros if none exist."""
    assignments = nearest_words(descriptors, centres)
    counts = np.bincount(assignments, minlength=len(centres)).astype(np.float32)
    if len(assignments):
        counts /= len(assignments)
    return counts
