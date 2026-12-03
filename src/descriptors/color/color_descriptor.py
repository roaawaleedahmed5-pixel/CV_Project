"""Colour descriptor with explicit uint8 and signed-z-score conventions."""
import numpy as np
import cv2

Z_RANGE = 3.0


def channel_statistics(channel):
    x = channel.astype(np.float64).ravel()
    mean = np.mean(x)
    centered = x - mean
    std = np.sqrt(np.mean(centered ** 2))
    if std < 1e-12:
        skewness = 0.0
        kurtosis = 0.0
    else:
        z = centered / std
        skewness = np.mean(z ** 3)
        kurtosis = np.mean(z ** 4)
    return [mean, std, skewness, kurtosis]


def normalized_histogram(channel, bins=16, value_range=(0.0, 1.0)):
    hist, _ = np.histogram(channel, bins=bins, range=value_range)
    return hist / hist.sum()


def bounded_rgb(image_z):
    """Fixed mapping for HSV only; does not modify signed RGB statistics."""
    return (np.clip(image_z, -Z_RANGE, Z_RANGE) + Z_RANGE) / (2 * Z_RANGE)


def color_descriptor(image_rgb, bins=16):
    if (not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3
            or image_rgb.shape[2] != 3 or image_rgb.size == 0
            or image_rgb.dtype not in (np.dtype('uint8'), np.dtype('float32'))
            or not np.isfinite(image_rgb).all()):
        raise ValueError('Expected nonempty RGB uint8 or finite signed RGB float32')
    signed = image_rgb.dtype == np.float32
    rgb = image_rgb if signed else image_rgb.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(bounded_rgb(rgb) if signed else rgb, cv2.COLOR_RGB2HSV)
    hsv[:, :, 0] /= 360.0
    if not signed:
        rgb = np.clip(rgb, 0, 1)
    hsv = np.clip(hsv, 0, 1)
    features = []
    for i in range(3):
        features.extend(channel_statistics(rgb[:, :, i]))
    for i in range(3):
        features.extend(channel_statistics(hsv[:, :, i]))
    for i in range(3):
        plane = rgb[:, :, i]
        if signed:
            features.extend(normalized_histogram(np.clip(plane, -Z_RANGE, Z_RANGE), bins, (-Z_RANGE, Z_RANGE)))
        else:
            features.extend(normalized_histogram(plane, bins))
    features.extend(normalized_histogram(hsv[:, :, 0], bins))
    return np.asarray(features, dtype=np.float32)
