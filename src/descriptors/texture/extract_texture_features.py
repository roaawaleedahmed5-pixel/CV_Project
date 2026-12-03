"""Export LBP and GLCM in the saved dataset manifest order."""

import argparse
import csv
import json
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import __version__ as pillow_version

from src.data_loader import load_rgb
from src.preprocessing.baseline import baseline_preprocessing
from src.descriptors.texture.texture_descriptor import TEXTURE_SETTINGS, extract_glcm, extract_lbp, texture_feature_dictionaries


ROOT = Path(__file__).resolve().parents[3]
MANIFEST_DIR = ROOT / 'data' / 'manifests'
DEFAULT_RAW_ROOT = ROOT / 'data' / 'raw'
SPLITS = ('train', 'val', 'test')
EXTRACTORS = {'lbp': extract_lbp, 'glcm': extract_glcm}
TIMING_COLUMNS = ('split', 'image_count', 'preprocessing_seconds', 'descriptor_seconds',
                  'mean_descriptor_ms', 'mean_preprocessing_and_descriptor_ms', 'matrix_bytes')


def read_manifest(split, manifest_dir=MANIFEST_DIR):
    if split not in SPLITS:
        raise ValueError(f'Unknown split: {split}')
    with (manifest_dir / f'{split}.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    ids = [row['image_id'] for row in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f'{split} must have a nonempty manifest with unique image IDs.')
    if any(not 0 <= int(row['label']) < 37 for row in rows):
        raise ValueError(f'Invalid breed label in the {split} manifest.')
    return rows


def baseline_settings(size):
    return {'resolution': [size, size], 'interpolation': 'bicubic',
            'aspect_ratio_policy': 'stretch', 'filter': None,
            'contrast': None, 'intensity_normalisation': None}


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _export_split(raw_root, destination, split, rows, preprocess, preprocessing, dictionaries):
    ids = np.asarray([row['image_id'] for row in rows], dtype=np.str_)
    labels = np.asarray([int(row['label']) for row in rows], dtype=np.int64)
    matrices = {method: np.empty((len(rows), len(columns)), dtype=np.float32)
                for method, columns in dictionaries.items()}
    descriptor_seconds = dict.fromkeys(EXTRACTORS, 0.0)
    preprocessing_seconds = 0.0
    expected_shape = tuple(preprocessing['resolution'])

    for index, row in enumerate(rows):
        image = load_rgb(raw_root / row['image_relative_path'])
        start = perf_counter()
        prepared = preprocess(image)
        preprocessing_seconds += perf_counter() - start
        if prepared.shape != (*expected_shape, 3):
            raise ValueError(f'{ids[index]} has shape {prepared.shape}; expected {(*expected_shape, 3)}.')
        for method, extract in EXTRACTORS.items():
            start = perf_counter()
            vector = extract(prepared)
            descriptor_seconds[method] += perf_counter() - start
            if vector.shape != matrices[method][index].shape or not np.isfinite(vector).all():
                raise ValueError(f'Invalid {method} vector for {ids[index]}.')
            matrices[method][index] = vector

    timings = {}
    for method, matrix in matrices.items():
        directory = destination / method
        np.save(directory / f'{split}_features.npy', matrix, allow_pickle=False)
        np.save(directory / f'{split}_labels.npy', labels, allow_pickle=False)
        np.save(directory / f'{split}_ids.npy', ids, allow_pickle=False)
        timings[method] = {
            'split': split, 'image_count': len(rows),
            'preprocessing_seconds': preprocessing_seconds,
            'descriptor_seconds': descriptor_seconds[method],
            'mean_descriptor_ms': 1000 * descriptor_seconds[method] / len(rows),
            'mean_preprocessing_and_descriptor_ms': (
                1000 * (preprocessing_seconds + descriptor_seconds[method]) / len(rows)
            ),
            'matrix_bytes': matrix.nbytes,
        }
    return timings


def export_texture_features(raw_root, output_dir, splits, preprocess, preprocessing, *,
                            manifest_dir=MANIFEST_DIR):
    """Export matching features, labels and IDs for an explicitly chosen preparation.

    `preprocessing['resolution']` is `[height, width]`. Each split is prepared
    in its manifest order. A new directory appears on success only.
    """
    raw_root, output_dir, manifest_dir = map(Path, (raw_root, output_dir, manifest_dir))
    splits = tuple(splits)
    if not splits or len(set(splits)) != len(splits):
        raise ValueError('Choose one or more unique splits.')
    if output_dir.exists():
        raise FileExistsError(f'Output directory already exists: {output_dir}')
    rows_by_split = {split: read_manifest(split, manifest_dir) for split in splits}
    sample = next(iter(rows_by_split.values()))[0]['image_relative_path']
    if not (raw_root / sample).is_file():
        raise FileNotFoundError(f'Raw image missing: {raw_root / sample}. Set PET_RAW_ROOT or --raw-root.')

    dictionaries = texture_feature_dictionaries(preprocessing)
    environment = {'python': platform.python_version(), 'numpy': np.__version__,
                   'pillow': pillow_version, 'platform': platform.platform(),
                   'machine': platform.machine(), 'processor': platform.processor()}
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.texture-', dir=output_dir.parent) as temporary:
        staging = Path(temporary) / 'package'
        for method in EXTRACTORS:
            (staging / method).mkdir(parents=True)
        timings = [_export_split(raw_root, staging, split, rows, preprocess, preprocessing, dictionaries)
                   for split, rows in rows_by_split.items()]
        for method, columns in dictionaries.items():
            directory = staging / method
            _write_json(directory / 'feature_dictionary.json', columns)
            _write_json(directory / 'config.json', {
                'method': method, 'preprocessing': preprocessing, 'splits': list(splits),
                'feature_count': len(columns), 'descriptor': TEXTURE_SETTINGS[method],
                'environment': environment,
                'timing_boundary': 'Image loading and file saving are excluded. '
                                   'Preprocessing time is shared across methods.',
            })
            with (directory / 'timing.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=TIMING_COLUMNS)
                writer.writeheader()
                writer.writerows(entry[method] for entry in timings)
        staging.rename(output_dir)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description='Export baseline LBP and GLCM on TRAIN and VAL.')
    parser.add_argument('--raw-root', type=Path,
                        default=Path(os.environ.get('PET_RAW_ROOT', DEFAULT_RAW_ROOT)))
    parser.add_argument('--size', type=int, choices=(64, 96, 128), default=128)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    destination = args.output_dir or ROOT / 'features' / 'texture' / f'baseline_{args.size}'

    def prepare(image):
        return baseline_preprocessing(image, size=args.size)

    try:
        exported = export_texture_features(args.raw_root, destination, ('train', 'val'),
                                           prepare, baseline_settings(args.size))
    except (OSError, ValueError) as error:
        parser.exit(status=1, message=f'{error}\n')
    print(f'Wrote LBP and GLCM TRAIN/VAL packages to {exported}')


if __name__ == '__main__':
    main()
