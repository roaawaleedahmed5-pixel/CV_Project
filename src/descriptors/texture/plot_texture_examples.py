"""Plot LBP and GLCM examples from different breeds in the saved TRAIN split."""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_rgb
from src.descriptors.texture.extract_texture_features import DEFAULT_RAW_ROOT, MANIFEST_DIR, ROOT, read_manifest
from src.preprocessing.baseline import baseline_preprocessing
from src.descriptors.texture.texture_descriptor import (GLCM_DIRECTIONS, GLCM_DISTANCES, GLCM_LEVELS, GLCM_STATS,
                                    LBP_BINS, extract_glcm, extract_lbp, lbp_code_image)


def save_texture_examples(raw_root, output, preprocess, *, manifest_dir=MANIFEST_DIR):
    """Save source images, LBP maps and histograms, and example GLCM statistics."""
    raw_root, output, manifest_dir = map(Path, (raw_root, output, manifest_dir))
    selected = {}
    for row in read_manifest('train', manifest_dir):
        selected.setdefault(row['label'], row)
        if len(selected) == 3:
            break
    if len(selected) < 3:
        raise ValueError('Need at least three breed labels in the TRAIN manifest.')
    if output.exists():
        raise FileExistsError(f'Figure already exists: {output}')
    figure, axes = plt.subplots(3, 4, figsize=(12, 8.2), layout='constrained')
    try:
        for index, row in enumerate(selected.values()):
            source = load_rgb(raw_root / row['image_relative_path'])
            prepared = preprocess(source)
            image_axis, map_axis, hist_axis, stats_axis = axes[index]
            image_axis.imshow(source)
            image_axis.set_title(row['image_id'], fontsize=9)
            image_axis.set_axis_off()
            map_axis.imshow(lbp_code_image(prepared), cmap='viridis', vmin=0, vmax=LBP_BINS - 1)
            map_axis.set_title('Uniform LBP codes', fontsize=9)
            map_axis.set_axis_off()
            hist_axis.bar(np.arange(LBP_BINS), extract_lbp(prepared)[:LBP_BINS], color='#216477')
            hist_axis.set(ylim=(0, 1), xticks=np.arange(LBP_BINS), xlabel='Code', ylabel='Fraction')
            hist_axis.set_title('Whole-image LBP histogram', fontsize=9)
            stats_axis.set_axis_off()
            stats_axis.set_title('GLCM at distance 1, angle 0°', fontsize=9)
            values = extract_glcm(prepared)[:len(GLCM_STATS)]
            table = stats_axis.table(cellText=[[name.title(), f'{value:.4f}']
                                              for name, value in zip(GLCM_STATS, values)],
                                     colWidths=[0.55, 0.42], cellLoc='left', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1, 1.35)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=150)
    finally:
        plt.close(figure)
    return output


def save_glcm_directional_comparison(raw_root, output, preprocess, *, manifest_dir=MANIFEST_DIR):
    """Plot all GLCM statistics for two cat breeds and one dog breed from TRAIN."""
    raw_root, output, manifest_dir = map(Path, (raw_root, output, manifest_dir))
    if output.exists():
        raise FileExistsError(f'Figure already exists: {output}')
    breeds = {}
    for row in read_manifest('train', manifest_dir):
        breeds.setdefault(row['label'], row)
    cats = [row for row in breeds.values() if row['species_id'] == '1'][:2]
    dogs = [row for row in breeds.values() if row['species_id'] == '2'][:1]
    examples = cats + dogs
    if len(examples) != 3:
        raise ValueError('Need two cat breeds and one dog breed in the TRAIN manifest.')
    directions = len(GLCM_DIRECTIONS)
    angle_labels = [f'{angle}°' for angle, _ in GLCM_DIRECTIONS]
    prepared = [preprocess(load_rgb(raw_root / row['image_relative_path'])) for row in examples]
    statistics = [extract_glcm(image).reshape(len(GLCM_DISTANCES), directions, len(GLCM_STATS))
                  for image in prepared]

    figure, axes = plt.subplots(2, 3, figsize=(12, 6.3), layout='constrained')
    figure.suptitle('GLCM statistics by distance and direction', fontsize=17, weight='bold')
    try:
        for stat, axis in enumerate(axes.flat[:len(GLCM_STATS)]):
            for row, values, colour in zip(examples, statistics, ('#046A81', '#982D52', '#776416')):
                for index in range(len(GLCM_DISTANCES)):
                    positions = np.arange(directions) + index * directions
                    label = row['breed_name'].replace('_', ' ').title() if index == 0 else None
                    axis.plot(positions, values[index, :, stat], 'o-', color=colour,
                              linewidth=1.45, markersize=4.5, label=label)
            title = 'Entropy (bits)' if GLCM_STATS[stat] == 'entropy' else GLCM_STATS[stat].title()
            axis.set_title(title, loc='left', weight='bold', fontsize=11)
            axis.set_xticks(range(directions * len(GLCM_DISTANCES)),
                            angle_labels * len(GLCM_DISTANCES), fontsize=8)
            axis.set_xlabel('     |     '.join(f'Distance {distance}' for distance in GLCM_DISTANCES),
                            fontsize=9)
            axis.axvline(directions - 0.5, linewidth=1, color='#CAD2D8')
            axis.grid(axis='y', linewidth=0.7, color='#E1E7EB')
            axis.set_axisbelow(True)
            axis.spines[['top', 'right']].set_visible(False)
        key = axes.flat[-1]
        key.set_axis_off()
        handles, labels = axes.flat[0].get_legend_handles_labels()
        key.legend(handles, labels, loc='upper left', frameon=False, title='TRAIN examples')
        height, width = prepared[0].shape[:2]
        key.text(0.06, 0.38, f'{width} × {height} inputs\n{GLCM_LEVELS} grayscale levels\n'
                 'Symmetric, normalized GLCMs',
                 color='#2F4652', va='top', transform=key.transAxes)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=160)
    finally:
        plt.close(figure)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path,
                        default=Path(os.environ.get('PET_RAW_ROOT', DEFAULT_RAW_ROOT)))
    parser.add_argument('--size', type=int, choices=(64, 96, 128), default=128)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--directional-output', type=Path,
                        help='Also save the GLCM statistics across directions and distances.')
    args = parser.parse_args()
    output = args.output or ROOT / 'results' / 'texture' / f'baseline_{args.size}_examples.png'
    if args.directional_output and args.directional_output.resolve() == output.resolve():
        parser.error('Choose distinct paths for the two figures.')
    if args.directional_output and args.directional_output.exists():
        parser.error(f'Figure already exists: {args.directional_output}')

    def prepare(image):
        return baseline_preprocessing(image, size=args.size)

    try:
        saved = save_texture_examples(args.raw_root, output, prepare)
        print(f'Saved {saved}')
        if args.directional_output:
            saved = save_glcm_directional_comparison(args.raw_root, args.directional_output, prepare)
            print(f'Saved {saved}')
    except (OSError, ValueError) as error:
        parser.exit(status=1, message=f'{error}\n')


if __name__ == '__main__':
    main()
