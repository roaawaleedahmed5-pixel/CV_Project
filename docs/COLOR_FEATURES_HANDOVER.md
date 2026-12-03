# Member 1 → Member 5: Colour feature handoff

**Status:** Full TRAIN and VAL baseline extraction completed. Classifier evaluation pending. This is a development baseline, not the final preprocessing configuration.

## 1. Files to use

All paths are relative to the repository root. The current output folder is `features/color/baseline_128/`.

| File | Purpose |
|---|---|
| `train_features.npy` | TRAIN matrix, (2944, 88), float32 |
| `train_labels.npy` | TRAIN breed labels, (2944,), int64 |
| `train_ids.txt` | TRAIN image IDs in matrix row order |
| `val_features.npy` | VAL matrix, (736, 88), float32 |
| `val_labels.npy` | VAL breed labels, (736,), int64 |
| `val_ids.txt` | VAL image IDs in matrix row order |
| `feature_dictionary.json` | List of 88 feature-column definitions |
| `extraction_summary.json` | Settings, versions, timing and matrix sizes |
| `train_preview.csv`, `val_preview.csv` | First 10 rows for inspection only |

Use the full `.npy` files, not the preview CSVs. No raw images are needed to evaluate these matrices. TEST features will be supplied after preprocessing choices are frozen. Do not use `baseline_smoke/` for evaluation.

## 2. Feature and dataset conventions

- Dataset: Oxford-IIIT Pet, 37 breed classes; labels are zero-based (0–36). Shared stratified split seed: 42. Official TEST is kept unchanged.
- Each row corresponds to one image in `data/manifests/train.csv` or `val.csv`, in the original manifest order. Do not shuffle features independently of labels or IDs.
- Input preprocessing: RGB uint8, bicubic resize to 128 × 128 with stretch; no filtering, contrast enhancement or intensity normalisation.
- Descriptor output is unstandardised float32. Histograms are already normalised to sum to one, which is part of the descriptor, not classifier standardisation.

| Zero-based columns | Meaning |
|---|---|
| 0–11 | RGB statistics (R, G, B) |
| 12–23 | HSV statistics (H, S, V) |
| 24–39 | Red histogram |
| 40–55 | Green histogram |
| 56–71 | Blue histogram |
| 72–87 | Hue histogram |

For each statistical channel, the order is mean, population standard deviation, skewness and Pearson kurtosis. Channels are scaled to [0,1]; hue is represented linearly. Each histogram contains 16 bins. The dictionary specifies exact names, computations, preprocessing and resolution.

## 3. Load and validate before classification

Run from the repository root. This check uses NumPy and the standard library only. It does not implement the classifier.

```python
from pathlib import Path
import csv
import json
import numpy as np

folder = Path('features/color/baseline_128')

def load_split(split, expected_n):
    X = np.load(folder / f'{split}_features.npy', allow_pickle=False)
    y = np.load(folder / f'{split}_labels.npy', allow_pickle=False)
    ids = (folder / f'{split}_ids.txt').read_text(encoding='utf-8').splitlines()
    with Path(f'data/manifests/{split}.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert X.shape == (expected_n, 88) and X.dtype == np.float32
    assert y.shape == (expected_n,) and y.dtype == np.int64
    assert np.isfinite(X).all() and np.all((y >= 0) & (y < 37))
    assert len(set(ids)) == expected_n
    assert ids == [r['image_id'] for r in rows]
    assert np.array_equal(y, [int(r['label']) for r in rows])
    assert np.all(X[:, 24:] >= 0)
    assert np.allclose(X[:, 24:].reshape(-1, 4, 16).sum(axis=2), 1, atol=1e-6)
    return X, y, ids

X_train, y_train, train_ids = load_split('train', 2944)
X_val, y_val, val_ids = load_split('val', 736)
assert not set(train_ids).intersection(val_ids)
entries = json.loads((folder / 'feature_dictionary.json').read_text(encoding='utf-8'))
assert len(entries) == 88
assert [e['index'] for e in entries] == list(range(88))
assert len({e['name'] for e in entries}) == 88
print('Colour baseline handoff checks passed.')
```

## 4. Member 5: what to implement now

1. Fit feature standardisation on TRAIN only, using per-column mean and standard deviation. Use a scale of 1 for constant columns. Apply the same fitted transformation to TRAIN and VAL; never fit VAL separately.
2. Implement 1-NN from scratch with NumPy and Euclidean distance. Predict each VAL breed using the nearest TRAIN vector. Vectorise the distance computation; avoid loops over TRAIN/VAL pairs. Return VAL accuracy and predictions in manifest order.
3. Implement K-NN from scratch with uniform voting and nearest-neighbour tie-breaking. Grid search K = 3, 5, 9, 15 and Euclidean/cosine distance on VAL separately for each feature set. Define safe handling for zero vectors in cosine distance. Record the results and selected setting. Report macro-F1 and confusion matrix as required for feature-set comparisons.
4. Keep the evaluator generic: accept arbitrary feature matrices, labels and IDs, not just 88 colour columns. Check matching IDs and labels before concatenating feature sets. Later assemble all handcrafted and ALL, and run library mRMR on ALL using TRAIN only, with k = 20, 50, 100 selected on VAL and the chosen ALL K-NN setting. Do not apply this mRMR grid to colour alone.

## 5. What Member 1 needs back

First priority: a reusable 1-NN evaluator (with TRAIN-only standardisation), its usage instructions, and the baseline colour VAL accuracy. A useful interface is `evaluate_1nn(X_train, y_train, X_val, y_val)` returning accuracy and predictions; the actual function name can be agreed with Member 5.

Member 1 will then generate separate TRAIN/VAL matrices for each preprocessing candidate. Use the identical descriptor and 1-NN settings, fitting a fresh scaler on each candidate's TRAIN matrix. Return one row per configuration containing its ID, VAL accuracy, feature count and extraction time per image (from Member 1's metadata). This supports Table 1.1. No TEST access is required for this stage.

For later integration, return the K-NN grid results, selected setting, VAL accuracy, macro-F1, confusion matrix and prediction time. Keep TEST evaluation separate until all choices have been frozen. Member 5 does not need to redo image preprocessing or colour feature extraction.

## 6. Recorded baseline extraction results

| Measure | TRAIN | VAL |
|---|---:|---:|
| Images processed | 2944 | 736 |
| Feature count per image | 88 | 88 |
| All values finite | Yes | Yes |
| Resize + descriptor time (s) | 38.7745 | 11.0886 |
| Mean time per image (ms) | 13.1707 | 15.0661 |
| Feature matrix bytes | 1,036,288 | 259,072 |

Timing excludes image loading and file saving. These are the reported local extraction results, not classifier results. The extractor checked finite values, histogram sums, label range and ID uniqueness during extraction. The saved-file validation above and the separate descriptor unit tests still need confirmed execution. No classification accuracy has been measured yet.

## 7. Reproduction (optional)

With the shared dataset available and the project Python environment activated, run from the root:

```powershell
python -m unittest discover -s tests -p "test_color_descriptor.py" -v
python -m src.descriptors.color.extract_color_features --smoke
python -m src.descriptors.color.extract_color_features
```

Dependencies include NumPy, Pillow and OpenCV (`opencv-python`). The smoke output is separate from the full output. See `docs/DATA_HANDOVER.md` for dataset setup and `docs/PREPROCESSING_HANDOVER.md` for the shared baseline.

Requirements basis: Milestone 1 project description, sections 1, 5–8, and the team's Milestone 1 work plan.
