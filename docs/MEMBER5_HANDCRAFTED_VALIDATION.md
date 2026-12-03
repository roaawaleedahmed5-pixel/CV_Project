# Handcrafted 1-NN and K-NN validation

Run from the repository root with NumPy installed. On `member5-c21`, use:

```powershell
python -m src.classifiers.run_handcrafted_validation c21
```

On `member5-without-c21`, use:

```powershell
python -m src.classifiers.run_handcrafted_validation baseline
```

The runner checks each cache against the split manifests and concatenates
colour, LBP, GLCM, HOG and pooled HOG in that order. It writes the combined
matrices, labels, IDs and JSON dictionary under `features/member5/<recipe>/`.
These files are generated locally from the tracked descriptor caches. C21
includes TRAIN, VAL and TEST matrices. The baseline has TRAIN and VAL caches.

The results CSV under `results/` includes Euclidean 1-NN and eight K-NN trials
per feature set. K-NN uses TRAIN-only column scaling, uniform votes and the
closest neighbour among tied classes. Exact distance ties follow TRAIN
manifest order. In cosine distance, two zero vectors have distance 0 and a
zero/nonzero pair has distance 1. When validation scores tie, choose smaller
K first, then Euclidean. TEST is excluded from scoring and selection.

## Full Milestone 1 evaluation

Install NumPy, `mrmr-selection==0.2.8`, and Matplotlib. From the repository
root, run the validation command for the corresponding branch:

```powershell
python -m src.classifiers.run_member5_final c21
```

The full run joins the handcrafted matrix with the frozen 768-column Swin-Tiny
cache and Member 4's VAL-selected 100-word BoVW cache. `ALL` has 2,846 columns
for C21 and 9,182 for the 128 × 128 baseline. The two learned feature blocks
use their own preparation. They are shared by both recipes.

Each run writes raw matrices and dictionaries under `features/member5/` and
writes the validation grid, accuracy, macro-F1, confusion matrices, per-method
extraction cost evidence, and classifier timings under `results/member5_final/`.
Classifier timings include scaling and prediction and exclude I/O. Extraction
timings and hardware come from the descriptor owners' recorded runs.

The selector fits on TRAIN. It uses the library's F-statistic relevance and
greedy quotient criterion, with a vectorised Pearson-correlation callback.
The library takes the absolute correlation and averages redundancy over already
selected columns. Constant TRAIN columns are excluded. Each requested size
uses the same frozen K-NN setting selected for full ALL. Each reported
selection time includes the TRAIN F-statistic calculation. A run can compute
it once and reuse the same scores for all three subset sizes. The protocol JSON
also records total selection wall time, including preparation. Selected column IDs are zero-based indices into the
ALL dictionary. Subset-size ties favour the smaller subset.

For C21, score the fixed choices on TEST after the validation command writes
`val_choices.json`:

```powershell
python -m src.classifiers.run_member5_final c21 --test
```

For the 128 × 128 branch, regenerate all three splits from one original photo
tree. A spot check of the published baseline found a HOG and pooled-HOG
discrepancy on one VAL image. The exporter keeps the published caches and
records how many rows differ from the regenerated TRAIN and VAL blocks.
Install Pillow and OpenCV in the same environment, then run:

```powershell
python -m src.classifiers.export_member5_baseline data/raw
python -m src.classifiers.run_member5_final baseline --baseline-cache features/member5/baseline/regenerated
python -m src.classifiers.run_member5_final baseline --baseline-cache features/member5/baseline/regenerated --test
```

After VAL and TEST, run `python -m src.classifiers.member5_report_tables c21` or replace
`c21` with `baseline`. This joins the saved split-level results into Tables
1.2–1.4 in the same results folder. The extraction, classifier and mRMR timing
CSVs provide the measurements for Table 1.5.
