# Member 3 gradient feature handoff

**Status:** The historical HOG and pooled-HOG development baseline remains available. The final primary C21 and extended C07 packages have both been extracted for TRAIN, VAL and TEST. Member 5 owns classifier evaluation.

## Final primary C21 packages

Member 1's frozen C21 recipe is applied **after loading the original RGB photograph and before HOG**: bicubic stretch to 64 × 64, then a per-channel 3 × 3 median filter with reflect padding. `src.preprocessing.final.prepare_c21` performs those operations once. `src.descriptors.hog.hog_descriptor.hog_and_pooled` then computes both vectors from that prepared image, sharing gradients and normalised blocks. The earlier `src.descriptors.hog.extract_gradient_features` script uses a different 128 × 128 baseline and does not create these final packages.

Run `python -B -m src.descriptors.hog.export_final_gradient` from the repository root, with the project's dependencies installed. `--raw-root` overrides `PET_RAW_ROOT`, which overrides `data/raw/`; the root must contain `images/` and `annotations/`. `--smoke` creates separate ignored ten-image TRAIN/VAL packages. Existing destinations are never overwritten. The full run creates `features/hog/final_C21/` and `features/pooled_hog/final_C21/`, leaving the baseline folders unchanged. Each final folder has matching `train`, `val` and `test` feature, label and Unicode ID `.npy` arrays, plus `feature_dictionary.json`, `config.json`, `timing.csv` and `extraction_summary.json`.

| Split | Images | Final HOG shape | Final pooled-HOG shape | Shared C21 + both descriptors (s) |
| --- | ---: | ---: | ---: | ---: |
| TRAIN | 2,944 | `(2944, 1764)` | `(2944, 36)` | 18.001 |
| VAL | 736 | `(736, 1764)` | `(736, 36)` | 4.242 |
| TEST | 3,669 | `(3669, 1764)` | `(3669, 36)` | 21.942 |

The measured per-image algorithm cost starts after image-file loading and includes C21 preparation plus the shared HOG/pooled-HOG calculation. It excludes saving and validation. The totals must not be added across the two folders: both vectors came from the same run. No TEST classifier score was calculated. Reopened arrays were checked for exact manifest ID/label order, shapes, dtype and finite values. The baseline CLI and baseline matrices below are retained only for the earlier development comparison.

## Final extended C07 packages

The same exporter also accepts `--config C07`. It uses `src.preprocessing.final.prepare_c07` **before HOG**: bicubic stretch to 96 × 96, with no median filter or other image operation. Run `python -B -m src.descriptors.hog.export_final_gradient --config C07` from the repository root. `--config C07 --smoke` produces separate, ignored ten-image TRAIN/VAL checks. The full run creates `features/hog/final_C07/` and `features/pooled_hog/final_C07/`; it does not overwrite C21 or the baseline. The package files and validation rules match the C21 section above.

| Split | Images | Final C07 HOG shape | Final C07 pooled-HOG shape | Shared C07 + both descriptors (s) |
| --- | ---: | ---: | ---: | ---: |
| TRAIN | 2,944 | `(2944, 4356)` | `(2944, 36)` | 31.756 |
| VAL | 736 | `(736, 4356)` | `(736, 36)` | 7.525 |
| TEST | 3,669 | `(3669, 4356)` | `(3669, 36)` | 31.676 |

These timings use the same boundary as C21 and are shared between the HOG and pooled-HOG packages. The full C07 export reopened and validated all six feature arrays against their manifest IDs and labels. No C07 TEST classifier score was calculated.

## Reused project files

- `data/manifests/train.csv` and `val.csv`: authoritative image IDs, breed labels and row order. The saved TEST manifest remains untouched for later final reporting.
- `src.data_loader.load_rgb`: reads original photographs as RGB uint8 at their original size, including the approved opaque-RGBA handling.
- `src.preprocessing.baseline.baseline_preprocessing`: bicubic resize with stretch. The baseline uses 128 x 128, with no filter, contrast change or intensity normalisation. It can also prepare 64 x 64 and 96 x 96 images.
- `docs/DATA_HANDOVER.md` and `docs/PREPROCESSING_HANDOVER.md`: shared dataset and baseline rules. `docs/COLOR_FEATURES_HANDOVER.md` is the parallel Family A handoff; its `*_ids.txt` format differs from the `*_ids.npy` format specified for this Member 3 package.

## Descriptor calculations

`src.descriptors.hog.hog_descriptor.hog_descriptor(prepared_rgb)` and `pooled_hog_descriptor(prepared_rgb)` accept an **already prepared** RGB image. Neither function resizes, filters, clips, casts to uint8 or changes the input. To get both outputs from one gradient and histogram calculation, call `hog_and_pooled(prepared_rgb)`. `gradient_components`, `cell_histograms` and `normalized_blocks` also expose the intermediate stages for tests and teaching figures.

The accepted input is a nonempty `(height, width, 3)` NumPy array of uint8 or finite floating-point values. Floating-point input retains its numeric scale, including negative values from `normalise_intensity`; it is not converted to a display image. Grayscale is `0.299 R + 0.587 G + 0.114 B` on that scale. Interior derivatives are `dx[y,x] = (gray[y,x+1] - gray[y,x-1])/2` and `dy[y,x] = (gray[y+1,x] - gray[y-1,x])/2`. The first and last row/column use one-sided differences; a single-pixel axis has zero derivative. Magnitude is `sqrt(dx^2 + dy^2)` and unsigned orientation is `atan2(dy,dx) mod 180` degrees. The gradient points toward increasing brightness; an edge line is perpendicular to it.

Each pixel votes its magnitude into the two neighbouring circular orientation bins, linearly by angle. Nine default bin centres are 0, 20, ..., 160 degrees, including interpolation across 160 to 0. A pixel belongs to exactly one 8 x 8 cell; this implementation does **not** interpolate votes across spatial cells. Each overlapping 2 x 2-cell block is L2-normalised as `v / sqrt(sum(v^2) + epsilon^2)` with `epsilon = 1e-6`; zero blocks remain zero. Blocks move one cell at a time. HOG flatten order is **block row, block column, within-block cell row, within-block cell column, orientation bin**. The output is a finite 1D float32 vector.

Pooled HOG starts from those same normalised blocks and averages corresponding entries over all block locations, then flattens cell row, cell column, bin. It is one explicit pooling design, not a fixed universal HOG definition. It retains the within-block cell/bin pattern but loses global block location. No later feature standardisation is done here; Member 5 fits that using TRAIN only.

The default configuration has 8-pixel cells, 9 bins, 2-cell blocks and stride 1. The descriptor functions accept `cell_size`, `bins`, `block_size`, `block_stride` and `epsilon` keyword arguments. Dimensions must be multiples of cell size and contain at least one full block; unsupported shapes raise an error. Expected lengths:

| Prepared image | HOG | Pooled HOG |
| --- | ---: | ---: |
| 64 x 64 | 1,764 | 36 |
| 96 x 96 | 4,356 | 36 |
| 128 x 128 | 8,100 | 36 |

This implementation uses the local cell histograms, overlapping blocks and contrast normalisation described by Dalal and Triggs, with the grayscale and no-spatial-interpolation choices stated above rather than claiming to reproduce their full detector: [Dalal and Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf).

## Files for Member 5

The two separate folders are `features/hog/baseline_128/` and `features/pooled_hog/baseline_128/`. Each contains:

| File | Meaning |
| --- | --- |
| `train_features.npy`, `val_features.npy` | float32 matrices in manifest row order |
| `train_labels.npy`, `val_labels.npy` | int64 breed labels 0-36, aligned by row |
| `train_ids.npy`, `val_ids.npy` | Unicode image IDs, loadable with `allow_pickle=False` |
| `feature_dictionary.json` | One definition per column, indexed from zero |
| `config.json` | Exact development preprocessing and descriptor settings |
| `timing.csv` | Per-image resize, common calculation, HOG vector, pooled vector and combined seconds |
| `extraction_summary.json` | Shapes, versions, hardware information, totals and memory |

Every dictionary entry has `index`, `name`, `method`, `computation`, `preprocessing` and `resolution`. A HOG entry identifies its block row/column, within-block cell row/column and orientation bin. A pooled entry identifies the within-block cell/bin and says that the entry was averaged across spatial block positions. The package is unstandardised; Member 5 must align IDs and labels with any other feature block before concatenation.

## Measured baseline run

The run used Windows 11, an Intel Core i7-7820HQ CPU at 2.90 GHz (8 logical CPUs), 15.88 GiB installed RAM, Python 3.14.0, NumPy 2.4.6 and Pillow 12.2.0. The CPU implementation ran in one process. Timing starts just before bicubic resize and ends after **both** HOG vectors are calculated. It excludes image loading, validation and disk saving. Resize, the common gradients/histograms/blocks, and the two vector finishing steps are timed separately. A standalone method cost is estimated as resize + common calculation + its own vector step, measured during the shared run. Do not add the two standalone estimates: they would double-count the common work.

| Split | Images | Resize (s) | Common calculation (s) | Both vectors combined (s) | Total pair (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| TRAIN | 2,944 | 6.489 | 13.283 | 0.274 | 20.046 |
| VAL | 736 | 1.606 | 3.469 | 0.071 | 5.146 |

| Split | HOG standalone estimate (ms/image) | Pooled standalone estimate (ms/image) | Shared pair (ms/image) |
| --- | ---: | ---: | ---: |
| TRAIN | 6.753 | 6.772 | 6.809 |
| VAL | 6.937 | 6.953 | 6.992 |

The TRAIN HOG array is `(2944, 8100)`, 95,385,600 bytes; VAL is `(736, 8100)`, 23,846,400 bytes. The pooled arrays are `(2944, 36)`, 423,936 bytes and `(736, 36)`, 105,984 bytes. These numbers count feature array payloads, not labels, IDs, JSON or in-memory working arrays.

## Reproduce and verify

Run from the repository root with NumPy and Pillow available:

```powershell
python -B -m unittest tests/test_hog_descriptor.py -v
python -B -m src.descriptors.hog.extract_gradient_features --smoke
python -B -m src.descriptors.hog.extract_gradient_features
```

`--raw-root PATH` overrides `PET_RAW_ROOT`, which overrides `data/raw/`. The root must contain `images/` and `annotations/`. `--size 64` and `--size 96` create separate `baseline_64/` and `baseline_96/` folders; `--smoke` creates separate folders with `_smoke` suffix and only 10 images per split. Do not use smoke outputs for evaluation. No TEST images are loaded by this script.

On this checkout, six HOG numerical tests passed, and the complete repository suite passed **60 tests**. The real-image smoke run processed 10 TRAIN and 10 VAL images. Full extraction processed all 2,944 TRAIN and 736 VAL images. Reopened arrays were checked for shape, dtype, finiteness, ID/label alignment with every manifest row, and dictionary index/name coverage.

The notebook `notebooks/04_hog_descriptor.ipynb` was executed with six TRAIN breeds and controlled synthetic images. Its saved figures are in `results/gradient_descriptor/`:

- `hog_walkthrough.png`: one real image from grayscale through gradients, a cell histogram, a normalised block and the pooled vector.
- `hog_breed_examples.png` and `hog_more_breeds.png`: six TRAIN breeds, with illustrative HOG edge drawings; the latter also shows actual pooled vectors.
- `hog_direction_examples.png`: three known brightness ramps showing gradient direction, perpendicular edge direction and bin votes.
- `hog_pooling_location_example.png`: the same white square moved by six cells. Full HOG cosine similarity is 0.000, while pooled-HOG similarity is 1.000 because the 36 averages are equal. This is a controlled descriptor example, not a classifier result; other shifts need not produce exact equality.

The green HOG drawings are illustrations, not the saved feature vectors.

## Remaining handoffs

- **Member 1:** The earlier controlled preprocessing study used these callable descriptors, and its VAL-selected C21 recipe is now frozen.
- **Member 5:** Use the separate, aligned `final_C21` packages for the primary handcrafted pipeline and `final_C07` packages for the extended pipeline. Fit downstream scaling and classifiers on TRAIN, choose settings on VAL, and report TEST only after freezing them. The older `baseline_128` packages remain development evidence.
