import numpy as np
import cv2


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


def normalized_histogram(channel, bins=16):
    hist, _ = np.histogram(
        channel,
        bins=bins,
        range=(0.0, 1.0)
    )

    return hist / hist.sum()


def color_descriptor(image_rgb, bins=16):
    if (
        image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.dtype != np.uint8
        or image_rgb.size == 0
    ):
        raise ValueError("Expected a nonempty RGB uint8 image")

    # Convert RGB values to [0, 1].
    rgb = image_rgb.astype(np.float32) / 255.0

    # Convert RGB to HSV.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # OpenCV float hue is in degrees.
    hsv[:, :, 0] /= 360.0

    rgb = np.clip(rgb, 0, 1)
    hsv = np.clip(hsv, 0, 1)

    features = []

    # RGB statistics
    for i in range(3):
        features.extend(
            channel_statistics(rgb[:, :, i])
        )

    # HSV statistics
    for i in range(3):
        features.extend(
            channel_statistics(hsv[:, :, i])
        )

    # RGB histograms
    for i in range(3):
        features.extend(
            normalized_histogram(rgb[:, :, i], bins)
        )

    # Hue histogram
    features.extend(
        normalized_histogram(hsv[:, :, 0], bins)
    )

    return np.asarray(features, dtype=np.float32)