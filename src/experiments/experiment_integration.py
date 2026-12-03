"""Verify colour results and connect reusable descriptor/classifier functions."""
import argparse
import importlib
import json
from pathlib import Path
import numpy as np
from src.experiments.run_color_experiments import ROOT, rows_for, validate_saved, dictionary, verify_baseline
from src.preprocessing.experiment_configs import CONFIGS, prepare
from src.data_loader import load_rgb


def load_split(folder, split):
    _, ids, labels = rows_for(split)
    X = np.load(folder / f'{split}_features.npy', allow_pickle=False)
    y = np.load(folder / f'{split}_labels.npy', allow_pickle=False)
    actual_ids = (folder / f'{split}_ids.txt').read_text(encoding='utf-8').splitlines()
    if X.ndim != 2 or X.shape[0] != len(ids) or X.shape[1] == 0 or X.dtype != np.float32 or not np.isfinite(X).all():
        raise ValueError(f'Invalid matrix: {folder}/{split}')
    if actual_ids != ids or y.dtype != np.int64 or not np.array_equal(y, labels):
        raise ValueError(f'Invalid manifest alignment: {folder}/{split}')
    return X, y


def color_folders():
    base = ROOT / 'features' / 'color'
    return {k: base / ('baseline_128' if k == 'C00' else f'experiments/{k}') for k in CONFIGS}


def verify_color():
    verify_baseline()
    for key, folder in color_folders().items():
        if key == 'C00': continue
        for split in ('train', 'val'):
            _, ids, labels = rows_for(split)
            X = validate_saved(folder, split, ids, labels)
            if np.any(X[:,24:] < 0) or np.any(X[:,24:] > 1):
                raise ValueError(f'{key} {split}: histogram out of range')
        actual = json.loads((folder/'feature_dictionary.json').read_text(encoding='utf-8'))
        if actual != dictionary(CONFIGS[key]):
            raise ValueError(f'{key}: dictionary mismatch')
        report = json.loads((folder/'extraction_summary.json').read_text(encoding='utf-8'))
        if report['config'] != CONFIGS[key].metadata() or report['smoke']:
            raise ValueError(f'{key}: metadata mismatch')
        for split in ('train','val'):
            X, _ = load_split(folder, split)
            if report[split]['shape'] != list(X.shape): raise ValueError('Summary shape mismatch')
        print(f'{key}: matrices, IDs, labels, histograms and dictionary PASS')
    print('All nine colour configurations verified.')


def extract_descriptor_matrix(split, raw_root, config, descriptor, limit=None):
    """Generic adapter; descriptor(prepared_rgb) returns a fixed 1D float32 vector."""
    rows, ids, y = rows_for(split, limit)
    vectors = []
    for row in rows:
        x = descriptor(prepare(load_rgb(raw_root / row['image_relative_path']), config))
        if not isinstance(x,np.ndarray) or x.ndim != 1 or x.size == 0 or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f'Invalid descriptor output: {row["image_id"]}')
        if vectors and x.shape != vectors[0].shape: raise ValueError('Variable descriptor length')
        vectors.append(x.copy())
    return np.stack(vectors), y, ids


def evaluate_color(evaluator):
    """Evaluator must return scalar accuracy in [0,1], fitting only TRAIN."""
    verify_color()
    results = {}
    for key, folder in color_folders().items():
        X, y = load_split(folder,'train'); V, v = load_split(folder,'val')
        result = evaluator(X,y,V,v)
        accuracy = float(result[0] if isinstance(result, tuple) else result)
        if not np.isfinite(accuracy) or not 0 <= accuracy <= 1: raise ValueError('Expected accuracy in [0,1]')
        results[key] = accuracy
        print(f'{key}: {accuracy:.2%}')
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluator', help='Member 5 callable, e.g. src.classifiers.evaluate_1nn:evaluate_1nn')
    a = p.parse_args()
    if not a.evaluator: verify_color(); return
    module, name = a.evaluator.split(':',1)
    results = evaluate_color(getattr(importlib.import_module(module),name))
    out = ROOT/'results'/'color_descriptor'/'val_accuracy.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump({'evaluator':a.evaluator,'accuracy':results},f,indent=2)
    print('Saved:',out)

if __name__ == '__main__': main()
