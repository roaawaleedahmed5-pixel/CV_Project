"""Turn Oxford photos and trimaps into Mask R-CNN training targets.

Decisions (see the report for the reasoning):
* Pet = trimap value 1 only. Background (2) and border (3) are non-pet, so the
  training target matches the pet-class answer key used for grading.
* Images whose trimap has no pet pixels are broken annotations. They are
  excluded from training and AP scoring by a rule that only reads the trimap.
* Photos stay at their original size. Mask R-CNN resizes internally and maps
  its predictions back, so boxes and masks are always in original pixels.
* TRAIN augmentation is a horizontal flip applied to photo, mask and box together.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data_loader import load_rgb
from src.semantic.data import RAW, rows

PET, BACKGROUND, BORDER = 1, 2, 3  # raw Oxford trimap values


def read_trimap(path: Path) -> np.ndarray:
    """Raw trimap values (1 pet, 2 background, 3 border) as a uint8 array."""
    with Image.open(path) as image:
        trimap = np.array(image)
    if trimap.ndim != 2 or not np.isin(trimap, (PET, BACKGROUND, BORDER)).all():
        raise ValueError(f"Unexpected trimap values in {path}: {np.unique(trimap)}")
    return trimap


def pet_mask(trimap: np.ndarray) -> np.ndarray:
    """Binary mask: 1 where the trimap says pet, 0 for background and border."""
    return (trimap == PET).astype(np.uint8)


def mask_box(mask: np.ndarray) -> np.ndarray:
    """Tight box [x1, y1, x2, y2] around the mask, with exclusive maxima.

    A one-pixel mask at column 4, row 7 gives [4, 7, 5, 8], so x2 - x1 is the
    width in pixels, which matches the COCO convention used by pycocotools.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Cannot box an empty mask")
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)


def make_target(mask: np.ndarray, image_id: int) -> dict:
    """Target dictionary in the format torchvision's Mask R-CNN expects (one pet).

    An empty mask (broken annotation) gives zero objects. Such images are never
    trained on or AP-scored; they only appear when exporting every TEST image.
    """
    if not mask.any():
        return {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64),
                "masks": torch.zeros(0, *mask.shape, dtype=torch.uint8), "image_id": image_id,
                "area": torch.zeros(0), "iscrowd": torch.zeros(0, dtype=torch.int64)}
    return {
        "boxes": torch.from_numpy(mask_box(mask))[None],           # [1, 4] float32
        "labels": torch.ones(1, dtype=torch.int64),                 # class 1 = pet
        "masks": torch.from_numpy(mask)[None],                      # [1, H, W] uint8
        "image_id": image_id,                                       # index into the split
        "area": torch.tensor([float(mask.sum())]),                  # pet pixels
        "iscrowd": torch.zeros(1, dtype=torch.int64),               # never a crowd
    }


def hflip(image: torch.Tensor, target: dict) -> tuple[torch.Tensor, dict]:
    """Mirror left-right. Photo, mask and box must move together."""
    width = image.shape[-1]
    target = dict(target)
    x1, y1, x2, y2 = target["boxes"].unbind(1)
    target["boxes"] = torch.stack([width - x2, y1, width - x1, y2], 1)
    target["masks"] = target["masks"].flip(-1)
    return image.flip(-1), target


class PetInstanceDataset(torch.utils.data.Dataset):
    """One item = (photo as float tensor [3, H, W] in 0..1, target dict).

    The photo is NOT normalised here: Mask R-CNN normalises internally.
    """

    def __init__(self, split: str, raw_root: Path = RAW, train: bool = False,
                 drop_empty: bool = True):
        self.split, self.raw_root, self.train = split, Path(raw_root), train
        records = rows(split)
        self.excluded = []
        self.records = []
        for record in records:
            if drop_empty and not (read_trimap(self.raw_root / record["trimap_relative_path"]) == PET).any():
                self.excluded.append(record["image_id"])
            else:
                self.records.append(record)

    def __len__(self):
        return len(self.records)

    def image_id(self, index: int) -> str:
        return self.records[index]["image_id"]

    def __getitem__(self, index: int):
        record = self.records[index]
        photo = load_rgb(self.raw_root / record["image_relative_path"])
        mask = pet_mask(read_trimap(self.raw_root / record["trimap_relative_path"]))
        if photo.shape[:2] != mask.shape:
            raise ValueError(f"Photo and trimap sizes differ for {record['image_id']}")
        image = torch.from_numpy(photo).permute(2, 0, 1).float() / 255
        target = make_target(mask, index)
        # torch's own RNG: the DataLoader seeds it per worker from the run seed.
        if self.train and torch.rand(1).item() < 0.5:
            image, target = hflip(image, target)
        return image, target


def collate(batch):
    """Photos have different sizes, so keep them as a list instead of stacking."""
    return tuple(zip(*batch))
