"""Common RGB image preparation for all three Milestone 2 classifiers."""

from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _rgb(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(image).convert("RGB")


def train_transform(size: int = 224, strength: float = 1.0):
    """At strength 1, use the agreed crop, flip, rotation and brightness/contrast."""
    if size < 1 or strength < 0:
        raise ValueError("size must be positive and strength nonnegative")
    crop_low = max(0.01, 1 - 0.2 * strength)
    ratio_delta = min(0.9, 0.1 * strength)
    return T.Compose([
        T.Lambda(_rgb),
        T.RandomResizedCrop(size, scale=(crop_low, 1.0),
                            ratio=(1 - ratio_delta, 1 + ratio_delta),
                            interpolation=InterpolationMode.BILINEAR, antialias=True),
        T.RandomHorizontalFlip(p=min(1.0, 0.5 * strength)),
        T.RandomRotation(10 * strength, interpolation=InterpolationMode.BILINEAR),
        T.ColorJitter(brightness=0.15 * strength, contrast=0.15 * strength),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def val_transform(size: int = 224):
    if size < 1:
        raise ValueError("size must be positive")
    return T.Compose([
        T.Lambda(_rgb),
        T.Resize((size, size), interpolation=InterpolationMode.BILINEAR, antialias=True),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
