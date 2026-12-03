# Member 2 texture feature handoff

Member 2 supplies two NumPy descriptors for Milestone 1. Member 1 can call them on prepared images for the preprocessing study. Member 5 can use the separate LBP and GLCM TRAIN and VAL packages in `features/texture/baseline_128/`. Their image IDs and labels match the manifests and Member 1’s colour cache. The 128 × 128 bicubic run is the development baseline, and the final export follows Member 1’s validation decision.

## Call the descriptors from preprocessing

```python
from src.preprocessing.baseline import baseline_preprocessing
from src.descriptors.texture.texture_descriptor import extract_glcm, extract_lbp

prepared = baseline_preprocessing(image_rgb, size=128)
lbp = extract_lbp(prepared)    # (50,), float32
glcm = extract_glcm(prepared)  # (40,), float32
```

Pass the image that actually comes out of the experiment’s preparation step. The functions accept RGB `uint8` and finite signed RGB `float32` from the repository’s per-image z-score normalizer. They use grayscale weights `0.299 R + 0.587 G + 0.114 B`. Pass the signed values directly for the normalization comparison. Display previews and `uint8` casts alter those values. LBP compares neighbouring values in the grayscale image. GLCM clips signed grayscale values to `[-3, 3]` and quantizes that fixed interval. Confirm and record this signed-input convention with Member 1 when defining the shared experiment.

| Descriptor | Settings and feature order |
|---|---|
| LBP · 50 columns | Radius-one square window with eight neighbours, traversed counter-clockwise from the right. A neighbour greater than or equal to the centre gives a 1. Patterns with at most two circular transitions are encoded by the number of ones, and code 9 groups the other patterns. Border centres are excluded. The five L1-normalized 10-bin histograms are ordered whole image, top left, top right, bottom left, and bottom right. |
| GLCM · 40 columns | Quantize to 16 equal-width bins in `[0, 255]` for `uint8` and `[-3, 3]` for signed z-scores. Count valid pairs at grid distances 1 and 2 and angles 0°, 45°, 90°, and 135°. At distance `d`, the `(row, column)` offsets are `(0, d)`, `(-d, d)`, `(-d, 0)`, and `(-d, -d)`. Symmetrize and normalize each matrix. Within each distance and angle, emit contrast, homogeneity, energy (square root of squared-probability sum), correlation, and base-2 entropy. Correlation is 1 for a zero-variance matrix. |

## Check the implementation

From the repository root in the team’s Python environment, run:

```powershell
python -B -m unittest discover -s tests -p 'test_texture*.py' -v
```

The tests verify known texture patterns, signed z-score inputs at the three project resolutions, and the feature package structure and row order. The full repo suite also uses OpenCV for Member 1’s colour code. The texture code uses NumPy, and the existing loader and preprocessing module use Pillow and Matplotlib.

If the team environment is missing these dependencies, install them from the repository root with `python -m pip install numpy Pillow matplotlib opencv-python` before running the tests and scripts.

## Reproduce the development baseline and figures

Obtain the original images from the team’s dataset copy and set `PET_RAW_ROOT` to the directory that contains `images/`. The saved manifest files already in the repo define the splits and the order. The baseline commands below use 128 × 128 bicubic resizing and the same preparation as Member 1’s initial colour cache.

```powershell
$env:PET_RAW_ROOT = 'C:\path\to\pet-dataset'
python -m src.descriptors.texture.extract_texture_features --output-dir features/texture/baseline_128_rerun
python -m src.descriptors.texture.plot_texture_examples --output results/texture/baseline_128_rerun_examples.png --directional-output results/texture/baseline_128_rerun_glcm_directional_comparison.png
```

Each export contains `lbp/` and `glcm/` with `<split>_features.npy`, `<split>_labels.npy`, `<split>_ids.npy`, `config.json`, `feature_dictionary.json`, and `timing.csv`. The baseline covers TRAIN and VAL. Timings separate image preparation from descriptor computation and exclude image loading and file writes. `matrix_bytes` records feature-matrix storage. The example figure and directional comparison use TRAIN images. Use a new destination for each run to keep prior outputs intact.

On a sample of 246 prepared TRAIN images, the 256-pattern LBP lookup and precomputed GLCM level codes reduced median descriptor-only time by about 13% and 14% respectively. The timings came from alternating the original and updated implementations on the same prepared inputs. These numbers measure execution time on one machine.

## Export final features after Member 1 selects preprocessing

Reuse Member 1’s agreed callable and copy the actual settings into the export metadata. The example below assumes `prepare_final` and `final_settings` have already been defined from that handoff. Include `resolution` as `[height, width]` in `final_settings`.

```python
import os

from src.descriptors.texture.extract_texture_features import export_texture_features
from src.descriptors.texture.plot_texture_examples import save_glcm_directional_comparison, save_texture_examples

raw_root = os.environ['PET_RAW_ROOT']
export_texture_features(
    raw_root, 'features/texture/final', ('train', 'val', 'test'),
    prepare_final, final_settings,
)
save_texture_examples(raw_root, 'results/texture/final_examples.png', prepare_final)
save_glcm_directional_comparison(
    raw_root, 'results/texture/final_glcm_directional_comparison.png', prepare_final,
)
```

For each method, expect 2,944 TRAIN rows, 736 VAL rows, and 3,669 TEST rows. Each LBP matrix has 50 columns and each GLCM matrix has 40. Send both method folders and the figures to Member 5. Feature dictionary indices start at zero within each block. Member 5 assigns the combined column offsets after checking that the IDs and labels line up with the other feature blocks. Write the report discussion using the measured VAL and TEST results once Member 5 returns them.
