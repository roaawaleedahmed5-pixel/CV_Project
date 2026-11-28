"""Shared baseline for handcrafted descriptors."""

from src.preprocessing.resize import resize_rgb


def baseline_preprocessing(image_rgb, size=128):
    return resize_rgb(
        image_rgb,
        size,
        size,
        interpolation="bicubic",
        aspect_ratio_policy="stretch"
    )