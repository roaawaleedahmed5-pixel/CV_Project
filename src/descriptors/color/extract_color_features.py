"""Extract baseline colour features in saved manifest order. Run from repo root."""
import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import cv2
import PIL
from src.data_loader import load_rgb
from src.preprocessing.baseline import baseline_preprocessing
from src.descriptors.color.color_descriptor import color_descriptor

ROOT = Path(__file__).resolve().parents[3]
BINS = 16
SIZE = 128


def feature_dictionary():
    prep = {'resolution': [SIZE, SIZE], 'interpolation': 'bicubic',
            'aspect_ratio_policy': 'stretch', 'filter': None,
            'contrast': None, 'intensity_normalisation': None}
    entries = []
    def add(name, computation):
        entries.append(dict(index=len(entries), name=name, method='color',
                            computation=computation, preprocessing=prep,
                            resolution=[SIZE, SIZE]))
    for channel in 'RGBHSV':
        for stat, formula in [('mean', 'mean(x)'), ('std', 'sqrt(mean((x-mean(x))^2))'),
                              ('skewness', 'mean(z^3); zero for constant channel'),
                              ('kurtosis', 'mean(z^4), Pearson; zero for constant channel')]:
            add(f'{channel}_{stat}', f'{formula}; x = {channel} channel in [0,1], z = (x-mean(x))/std')
    for channel in 'RGBH':
        for i in range(BINS):
            interval = f'[{i/BINS}, {(i+1)/BINS}' + (']' if i == BINS-1 else ')')
            add(f'{channel}_hist_{i:02d}', f'Fraction of {channel} pixels in {interval}, channel range [0,1]')
    return entries


def extract_split(split, raw_root, out, limit=None):
    with (ROOT/'data'/'manifests'/f'{split}.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError('Empty manifest')
    ids = [r['image_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate image IDs')
    labels = np.asarray([int(r['label']) for r in rows], dtype=np.int64)
    if not np.all((labels >= 0) & (labels < 37)):
        raise ValueError('Invalid breed label')
    X = np.empty((len(rows), 24+4*BINS), dtype=np.float32)
    elapsed = []
    for i, row in enumerate(rows):
        rgb = load_rgb(raw_root / row['image_relative_path'])
        start = time.perf_counter()
        prepared = baseline_preprocessing(rgb, size=SIZE)
        vector = color_descriptor(prepared, bins=BINS)
        elapsed.append(time.perf_counter()-start)
        if vector.shape != (X.shape[1],) or vector.dtype != np.float32 or not np.isfinite(vector).all():
            raise ValueError(f'Invalid vector: {ids[i]}')
        if not np.allclose(vector[24:].reshape(4, BINS).sum(axis=1), 1, atol=1e-6):
            raise ValueError(f'Invalid histograms: {ids[i]}')
        X[i] = vector
        if (i+1)%250 == 0 or i+1 == len(rows):
            print(f'{split}: {i+1}/{len(rows)}', flush=True)
    np.save(out/f'{split}_features.npy', X)
    np.save(out/f'{split}_labels.npy', labels)
    (out/f'{split}_ids.txt').write_text('\n'.join(ids)+'\n', encoding='utf-8')
    with (out/f'{split}_preview.csv').open('w', encoding='utf-8', newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['image_id','label']+[e['name'] for e in feature_dictionary()])
        writer.writerows([ids[i], int(labels[i]), *X[i]] for i in range(min(10,len(ids))))
    result = dict(shape=list(X.shape), dtype=str(X.dtype), all_finite=True,
                  total_extraction_seconds=sum(elapsed), mean_ms_per_image=1000*np.mean(elapsed),
                  timing_boundary='resize + descriptor; excludes image loading and file saving',
                  matrix_bytes=X.nbytes)
    print(split, result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root', type=Path, default=Path(os.environ.get('PET_RAW_ROOT', ROOT/'data'/'raw')))
    p.add_argument('--smoke', action='store_true', help='Extract 10 images per split to a separate folder')
    args=p.parse_args()
    out=ROOT/'features'/'color'/('baseline_smoke' if args.smoke else 'baseline_128')
    out.mkdir(parents=True, exist_ok=True)
    report={'bins': BINS, 'resolution':[SIZE,SIZE], 'python':platform.python_version(),
            'numpy':np.__version__, 'opencv':cv2.__version__, 'pillow':PIL.__version__,
            'platform':platform.platform(), 'processor':platform.processor(), 'smoke':args.smoke}
    for split in ('train','val'):
        report[split]=extract_split(split,args.raw_root,out,10 if args.smoke else None)
    (out/'feature_dictionary.json').write_text(json.dumps(feature_dictionary(),indent=2),encoding='utf-8')
    (out/'extraction_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Saved:',out)


if __name__ == '__main__':
    main()
