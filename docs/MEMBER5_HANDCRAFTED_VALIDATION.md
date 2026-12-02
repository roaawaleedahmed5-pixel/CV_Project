# Handcrafted 1-NN and K-NN validation

Run from the repository root with NumPy installed. On `member5-c21`, use:

```powershell
python -m src.run_handcrafted_validation c21
```

On `member5-without-c21`, use:

```powershell
python -m src.run_handcrafted_validation baseline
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
