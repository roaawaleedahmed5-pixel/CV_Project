# Shared Preprocessing Baseline

Members 1, 2 and 3 should use the following baseline during handcrafted descriptor development.

| Parameter | Setting |
|---|---|
| Input format | RGB uint8 |
| Resolution | 128 × 128 |
| Interpolation | Bicubic |
| Aspect ratio policy | Stretch |
| Filtering | None |
| Contrast enhancement | None |
| Intensity normalisation | None |

## Usage

```python
from src.preprocessing.baseline import baseline_preprocessing

prepared_image = baseline_preprocessing(image_rgb)
features = extract_descriptor(prepared_image)
```

Keep descriptor implementations independent of preprocessing. The resolution must remain configurable to support later experiments.

## Important Notes

- This is a temporary development baseline, not the final preprocessing configuration.
- Member 1 will investigate preprocessing configurations using 1-NN validation accuracy.
- Members 2 and 3 can develop their descriptors independently without waiting for these experiments.
- Member 4 should follow the separate transformer and BoVW preprocessing requirements.
- All members must use the shared dataset manifests and image loader.