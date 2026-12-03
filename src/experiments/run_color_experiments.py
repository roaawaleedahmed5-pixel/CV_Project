"""Generate TRAIN/VAL colour features for fixed preprocessing experiments."""
import argparse
import csv
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import cv2
import PIL
from src.data_loader import load_rgb
from src.descriptors.color.color_descriptor import color_descriptor
from src.descriptors.color.extract_color_features import feature_dictionary
from src.preprocessing.experiment_configs import CONFIGS, BLOCKED, prepare

ROOT = Path(__file__).resolve().parents[2]
BINS = 16


def dictionary(config):
    entries = feature_dictionary()
    for e in entries:
        e['preprocessing'] = config.metadata()
        e['resolution'] = [config.size, config.size]
    if config.operation == 'intensity_normalisation':
        for e in entries:
            i = e['index']
            if i < 12:
                e['computation'] = e['computation'].replace('channel in [0,1]', 'signed z-score channel (unclipped)')
            elif i < 24 or i >= 72:
                e['computation'] += '; HSV from RGB_z clipped to [-3,3] then mapped by (z+3)/6'
            else:
                channel = 'RGB'[(i-24)//16]
                b = (i-24)%16
                lo, hi = -3+6*b/16, -3+6*(b+1)/16
                closing = ']' if b == 15 else ')'
                e['computation'] = f'Fraction of {channel} z-score pixels clipped to [-3,3] in [{lo}, {hi}{closing}'
    return entries


def rows_for(split, limit=None):
    with (ROOT/'data'/'manifests'/f'{split}.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))[:limit]
    ids = [r['image_id'] for r in rows]
    labels = np.array([int(r['label']) for r in rows], dtype=np.int64)
    if not ids or len(set(ids)) != len(ids) or not np.all((labels >= 0) & (labels < 37)):
        raise ValueError(f'Invalid {split} manifest')
    return rows, ids, labels


def validate_saved(folder, split, ids, labels):
    X = np.load(folder/f'{split}_features.npy', allow_pickle=False)
    y = np.load(folder/f'{split}_labels.npy', allow_pickle=False)
    saved_ids = (folder/f'{split}_ids.txt').read_text(encoding='utf-8').splitlines()
    if X.shape != (len(ids), 88) or X.dtype != np.float32 or not np.isfinite(X).all():
        raise ValueError(f'Invalid {split} feature matrix')
    if y.dtype != np.int64 or not np.array_equal(y, labels) or saved_ids != ids:
        raise ValueError(f'{split} labels or IDs do not match manifest order')
    if not np.allclose(X[:,24:].reshape(-1,4,BINS).sum(axis=2), 1, atol=1e-6):
        raise ValueError(f'Invalid {split} histograms')
    return X


def extract(config, split, raw_root, folder, limit):
    rows, ids, labels = rows_for(split, limit)
    X = np.empty((len(rows),88), dtype=np.float32)
    elapsed = 0.0
    for i, row in enumerate(rows):
        rgb = load_rgb(raw_root/row['image_relative_path'])
        start = time.perf_counter()
        vector = color_descriptor(prepare(rgb,config), bins=BINS)
        elapsed += time.perf_counter()-start
        if vector.shape != (88,) or vector.dtype != np.float32 or not np.isfinite(vector).all():
            raise ValueError(f'Invalid descriptor for {ids[i]}')
        X[i] = vector
        if (i+1)%250 == 0 or i+1 == len(rows):
            print(f'{config.id} {split}: {i+1}/{len(rows)}', flush=True)
    np.save(folder/f'{split}_features.npy',X)
    np.save(folder/f'{split}_labels.npy',labels)
    (folder/f'{split}_ids.txt').write_text('\n'.join(ids)+'\n',encoding='utf-8')
    validate_saved(folder,split,ids,labels)
    return {'shape':list(X.shape),'dtype':str(X.dtype),'all_finite':True,
            'total_extraction_seconds':elapsed,'mean_ms_per_image':1000*elapsed/len(rows),
            'timing_boundary':'resize + optional operation + descriptor; excludes loading and saving'}


def verify_baseline():
    folder = ROOT/'features'/'color'/'baseline_128'
    for split in ('train','val'):
        _, ids, labels = rows_for(split)
        X = validate_saved(folder, split, ids, labels)
        print(f'Baseline {split}: {X.shape}, IDs, labels, histograms PASS')
    actual = json.loads((folder/'feature_dictionary.json').read_text(encoding='utf-8'))
    if actual != feature_dictionary():
        raise ValueError('Baseline dictionary differs from current extractor dictionary')
    print('Baseline dictionary PASS')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root', type=Path, default=Path(os.environ.get('PET_RAW_ROOT',ROOT/'data'/'raw')))
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--configs', nargs='+', choices=[*CONFIGS,*BLOCKED], default=[k for k in CONFIGS if k!='C00'])
    p.add_argument('--verify-baseline', action='store_true')
    args = p.parse_args()
    if args.verify_baseline:
        verify_baseline(); return
    for key in args.configs:
        if key in BLOCKED: p.error(f'{key} blocked: {BLOCKED[key]}')
    base = ROOT/'features'/'color'/('experiments_smoke' if args.smoke else 'experiments')
    base.mkdir(parents=True,exist_ok=True)
    for key in dict.fromkeys(args.configs):
        config = CONFIGS[key]
        destination = base/key
        if destination.exists():
            raise FileExistsError(f'{destination} exists; move it aside before rerunning (no overwrite).')
        with tempfile.TemporaryDirectory(dir=base,prefix=f'.{key}_') as tmp:
            folder = Path(tmp)/'complete'; folder.mkdir()
            report = {'config':config.metadata(),'bins':BINS,'smoke':args.smoke,
                      'python':platform.python_version(),'numpy':np.__version__,
                      'opencv':cv2.__version__,'pillow':PIL.__version__}
            for split in ('train','val'):
                report[split] = extract(config,split,args.raw_root,folder,10 if args.smoke else None)
            (folder/'feature_dictionary.json').write_text(json.dumps(dictionary(config),indent=2),encoding='utf-8')
            (folder/'extraction_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            folder.rename(destination)
        print(f'Saved: {destination}',flush=True)



if __name__ == '__main__':
    main()
