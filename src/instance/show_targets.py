"""Draw dataset targets over TRAIN photos, unflipped and flipped, to check alignment.

python -m src.instance.show_targets
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .data import PetInstanceDataset, hflip

OUT = Path("results/instance")


def draw(ax, image, target, title):
    ax.imshow(image.permute(1, 2, 0).numpy())
    mask = target["masks"][0].numpy().astype(bool)
    overlay = np.zeros((*mask.shape, 4))
    overlay[mask] = [1, 0.55, 0, 0.45]
    ax.imshow(overlay)
    x1, y1, x2, y2 = target["boxes"][0].tolist()
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime", lw=2.5))
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def main(names=("Abyssinian_10", "Bengal_101", "beagle_100", "Birman_108", "pug_1", "yorkshire_terrier_10")):
    data = PetInstanceDataset("train")
    index = {data.image_id(i): i for i in range(len(data))}
    names = [n for n in names if n in index]
    fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names), 7.5))
    for col, name in enumerate(names):
        image, target = data[index[name]]  # train=False here, so never randomly flipped
        draw(axes[0, col], image, target, f"{name}\noriginal")
        draw(axes[1, col], *hflip(image, target), "flipped together")
    fig.suptitle("TRAIN targets from PetInstanceDataset: mask (orange) and box (green)\n"
                 f"{len(data)} TRAIN images used, {len(data.excluded)} excluded (empty trimap)",
                 fontsize=13, weight="bold")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "train_targets.png", dpi=90)
    print("saved", OUT / "train_targets.png")


if __name__ == "__main__":
    main()
