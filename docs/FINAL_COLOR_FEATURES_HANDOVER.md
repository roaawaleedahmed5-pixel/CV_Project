# Final colour feature packages — Member 5

Run `python -m src.descriptors.color.export_final_color --smoke` then `python -m src.descriptors.color.export_final_color` from repository root with original dataset in data/raw or PET_RAW_ROOT. Smoke exports TRAIN/VAL only, 10 each, to separate folders. Full exports both frozen recipes to features/color/final_C21 and features/color/final_C07. Existing destinations are refused to avoid overwriting. To resume after one package completes, use `--config C07` or `--config C21` for the missing one. Full exporter verifies TRAIN/VAL against the first 88 columns of combined caches in features/handcrafted/round3/C21 and experiments/C07. Keep those caches locally until export succeeds.

Each folder contains train/val/test_features.npy (float32, 2944/736/3669 × 88), corresponding _labels.npy (int64, 0–36), _ids.txt (one image ID per row), feature_dictionary.json, config.json, extraction_summary.json, sha256.json. Dictionary indices 0–23: RGBHSV mean, population std, skewness, Pearson kurtosis in channel order; 24–87: R,G,B,H histograms (16 bins each, fractions, normalized channels [0,1]). Each dictionary entry documents index, name, method, computation, preprocessing and resolution. Constant channels have zero skewness/kurtosis. No scaling or weighting has been applied.

```python
from pathlib import Path
import numpy as np
p = Path('features/color/final_C21')
X = np.load(p/'train_features.npy', allow_pickle=False)
y = np.load(p/'train_labels.npy', allow_pickle=False)
ids = (p/'train_ids.txt').read_text(encoding='utf-8').splitlines()
```

Verify all blocks against authoritative manifests before concatenating. Other descriptor packages may store IDs as Unicode .npy. Concatenate colour, LBP, GLCM, HOG, pooled HOG in that order; assign global dictionary offsets. Then concatenate handcrafted, frozen backbone and BoVW for ALL. Fit feature standardization on TRAIN only; apply to VAL and TEST. mRMR on ALL, TRAIN only, choose k in {20,50,100} on VAL; use original selected feature values for classifier scaling. Tune K-NN on VAL as assignment specifies, freeze settings, evaluate TEST once. Primary C21 is assignment-compliant; extended C07 is separately reported, never select between them on TEST. Report both protocols explicitly.
