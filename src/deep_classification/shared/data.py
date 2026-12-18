"""Small manifest-backed dataset; only TRAIN and VAL can be opened here."""

import csv
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from src.data_loader import load_rgb


class PetClassificationDataset(Dataset):
    def __init__(self, split: str, raw_root: str | Path, manifest_dir: str | Path,
                 transform, limit: int | None = None):
        if split not in {"train", "val"}:
            raise ValueError("Training dataset only permits train and val")
        if transform is None:
            raise ValueError("A split-specific transform is required")
        manifest_dir = Path(manifest_dir)
        with (manifest_dir / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        ids = (manifest_dir / f"{split}_ids.txt").read_text(encoding="utf-8").splitlines()
        mapping = json.loads((manifest_dir / "label_mapping.json").read_text(encoding="utf-8"))
        expected = {"train": 2944, "val": 736}[split]
        if (len(rows) != expected or len(ids) != expected or len(mapping) != 37
                or [row["image_id"] for row in rows] != ids or len(set(ids)) != expected
                or any(row["split"] != split or int(row["label"]) not in range(37)
                       or int(row["official_class_id"]) != int(row["label"]) + 1
                       for row in rows)):
            raise ValueError(f"Invalid {split} manifest or ID list")
        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be positive")
            rows = rows[:limit]
        self.rows = rows
        self.raw_root = Path(raw_root)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.fromarray(load_rgb(self.raw_root / row["image_relative_path"]))
        return self.transform(image), int(row["label"])
