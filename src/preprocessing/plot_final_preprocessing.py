"""Generate real TRAIN-only before/after examples and intensity histograms."""
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from src.data_loader import load_rgb
from src.experiments.run_color_experiments import ROOT, rows_for
from src.preprocessing.experiment_configs import CONFIGS, prepare
from src.preprocessing.final import prepare_c21, prepare_c07


def main():
    rows, _, _ = rows_for('train')
    raw = Path(os.environ.get('PET_RAW_ROOT', ROOT/'data'/'raw'))
    out = ROOT/'results'/'preprocessing'/'final_study'
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for index in rng.choice(len(rows), 3, replace=False):
        row = rows[index]; rgb = load_rgb(raw/row['image_relative_path'])
        images = [('Original', rgb)] + [(key, prepare(rgb, c)) for key,c in CONFIGS.items()] + [('C21 final',prepare_c21(rgb))]
        fig, axes = plt.subplots(len(images), 2, figsize=(9, 2.1*len(images)))
        for (name, image), (ax,hist) in zip(images,axes):
            signed = image.dtype.kind == 'f'
            display = (np.clip(image,-3,3)+3)/6 if signed else image
            ax.imshow(display); ax.set_title(name + (' (mapped for display)' if signed else '')); ax.axis('off')
            for channel, color in enumerate(('r','g','b')):
                hist.hist(image[...,channel].ravel(), bins=32, range=None if signed else (0,255), density=True, histtype='step', color=color)
            hist.set_xlabel('Signed z-score' if signed else 'Pixel intensity'); hist.set_ylabel('Density')
        fig.suptitle(f"TRAIN image: {row['image_id']}"); fig.tight_layout(); fig.savefig(out/f"before_after_{row['image_id']}.png",dpi=130); plt.close(fig)
    print('Saved figures:',out)

if __name__=='__main__': main()
