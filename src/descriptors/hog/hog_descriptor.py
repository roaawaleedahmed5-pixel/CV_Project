"""Handwritten HOG and spatially pooled HOG for already prepared RGB images.

The input is never resized here. Flattened HOG order is block row, block
column, cell row, cell column, then orientation bin. Pooled HOG averages the
normalised blocks over block row and column before flattening.
"""

from numbers import Integral, Real

import numpy as np


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _settings(cell_size, bins, block_size, block_stride, epsilon):
    cell_size = _positive_integer(cell_size, "cell_size")
    bins = _positive_integer(bins, "bins")
    block_size = _positive_integer(block_size, "block_size")
    block_stride = _positive_integer(block_stride, "block_stride")
    if isinstance(epsilon, (bool, np.bool_)) or not isinstance(epsilon, Real):
        raise ValueError("epsilon must be a finite positive real number")
    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a finite positive real number")
    return cell_size, bins, block_size, block_stride, epsilon


def gradient_components(image_rgb):
    """Return grayscale, dx, dy, magnitude and unsigned angle in degrees.

    Grayscale = 0.299 R + 0.587 G + 0.114 B, on the input's numeric scale.
    Interior derivatives are (next - previous)/2. At outer edges use a
    one-sided difference; a single-pixel axis has zero derivative. Angles use
    arctan2(dy, dx) modulo 180. Signed finite floats stay signed and unclipped.
    """
    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or min(image_rgb.shape[:2]) < 1:
        raise ValueError("image_rgb must have nonempty shape (height, width, 3)")
    if image_rgb.dtype != np.uint8 and image_rgb.dtype.kind != "f":
        raise ValueError("image_rgb must be uint8 or a finite floating-point array")
    if not np.isfinite(image_rgb).all():
        raise ValueError("image_rgb must contain only finite values")
    rgb = image_rgb.astype(np.float64)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    dx = np.zeros_like(gray)
    dy = np.zeros_like(gray)
    if gray.shape[1] > 1:
        dx[:, 0] = gray[:, 1] - gray[:, 0]
        dx[:, -1] = gray[:, -1] - gray[:, -2]
        dx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) / 2
    if gray.shape[0] > 1:
        dy[0, :] = gray[1, :] - gray[0, :]
        dy[-1, :] = gray[-1, :] - gray[-2, :]
        dy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) / 2
    magnitude = np.hypot(dx, dy)
    angle = np.mod(np.degrees(np.arctan2(dy, dx)), 180.0)
    if not np.isfinite(magnitude).all():
        raise ValueError("gradient magnitude overflowed; use smaller finite input values")
    return gray, dx, dy, magnitude, angle


def cell_histograms(magnitude, angle, cell_size=8, bins=9):
    """Vote each pixel into its cell's two nearest circular orientation bins.

    Bin centres are 0, 180/bins, ..., 180*(bins-1)/bins degrees. No spatial
    interpolation is applied; each pixel belongs to exactly one cell.
    """
    cell_size = _positive_integer(cell_size, "cell_size")
    bins = _positive_integer(bins, "bins")
    if not isinstance(magnitude, np.ndarray) or not isinstance(angle, np.ndarray) or magnitude.ndim != 2 or magnitude.shape != angle.shape:
        raise ValueError("magnitude and angle must be equal-shaped 2D arrays")
    height, width = magnitude.shape
    if height == 0 or width == 0 or height % cell_size or width % cell_size:
        raise ValueError("image height and width must be nonzero multiples of cell_size")
    if not np.isfinite(magnitude).all() or not np.isfinite(angle).all() or np.any(magnitude < 0):
        raise ValueError("magnitude must be finite and nonnegative; angle must be finite")
    nrows, ncols = height // cell_size, width // cell_size
    rows = np.arange(height)[:, None] // cell_size
    cols = np.arange(width)[None, :] // cell_size
    cell_index = np.broadcast_to(rows * ncols + cols, (height, width)).ravel()
    position = np.mod(angle, 180.0).ravel() * (bins / 180.0)
    lower = np.floor(position).astype(np.intp)
    fraction = position - lower
    votes = magnitude.ravel().astype(np.float64)
    hist = np.zeros((nrows * ncols, bins), dtype=np.float64)
    np.add.at(hist, (cell_index, lower), votes * (1 - fraction))
    np.add.at(hist, (cell_index, (lower + 1) % bins), votes * fraction)
    return hist.reshape(nrows, ncols, bins)


def normalized_blocks(histograms, block_size=2, block_stride=1, epsilon=1e-6):
    """Return L2-normalised overlapping blocks as (row, col, cell row, cell col, bin)."""
    block_size = _positive_integer(block_size, "block_size")
    block_stride = _positive_integer(block_stride, "block_stride")
    if isinstance(epsilon, (bool, np.bool_)) or not isinstance(epsilon, Real) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a finite positive real number")
    if not isinstance(histograms, np.ndarray) or histograms.ndim != 3 or min(histograms.shape) < 1:
        raise ValueError("histograms must be a nonempty 3D array")
    if not np.isfinite(histograms).all() or np.any(histograms < 0):
        raise ValueError("histograms must be finite and nonnegative")
    if min(histograms.shape[:2]) < block_size:
        raise ValueError("image must contain at least block_size cells on both axes")
    windows = np.lib.stride_tricks.sliding_window_view(
        histograms, (block_size, block_size), axis=(0, 1)
    )[::block_stride, ::block_stride]
    blocks = windows.transpose(0, 1, 3, 4, 2)
    norms = np.sqrt(np.sum(blocks * blocks, axis=(2, 3, 4), keepdims=True) + float(epsilon) ** 2)
    return blocks / norms


def hog_and_pooled(image_rgb, *, cell_size=8, bins=9, block_size=2, block_stride=1, epsilon=1e-6):
    """Compute both finite float32 vectors while sharing gradients and blocks."""
    cell_size, bins, block_size, block_stride, epsilon = _settings(
        cell_size, bins, block_size, block_stride, epsilon
    )
    _, _, _, magnitude, angle = gradient_components(image_rgb)
    hist = cell_histograms(magnitude, angle, cell_size, bins)
    blocks = normalized_blocks(hist, block_size, block_stride, epsilon)
    hog = np.asarray(blocks.ravel(), dtype=np.float32)
    pooled = np.asarray(blocks.mean(axis=(0, 1)).ravel(), dtype=np.float32)
    if not np.isfinite(hog).all() or not np.isfinite(pooled).all():
        raise ValueError("descriptor output must be finite")
    return hog, pooled


def hog_descriptor(image_rgb, **settings):
    """Return block-normalised HOG for an already prepared RGB image."""
    return hog_and_pooled(image_rgb, **settings)[0]


def pooled_hog_descriptor(image_rgb, **settings):
    """Return block-location-averaged HOG for an already prepared RGB image."""
    return hog_and_pooled(image_rgb, **settings)[1]
