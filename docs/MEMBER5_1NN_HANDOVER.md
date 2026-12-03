# Colour baseline 1-NN evaluation

The colour baseline scored **10.8696% VAL accuracy (80 of 736 correct)**.
The run used 2,944 TRAIN examples and 88 features per image from the 128 × 128
bicubic stretch baseline. The CLI checks the cached image IDs and labels
against the split manifests before classification.

## Reproduce the score

Run from the repository root with NumPy installed:

```powershell
python -m src.classifiers.evaluate_1nn features/color/baseline_128 --predictions results/color_baseline_1nn_val_predictions.csv
```

The CSV records the image ID, actual label and predicted label in VAL manifest
order. Omit `--predictions` to print the score without writing a CSV.

## Score another preprocessing configuration

Pass the directory holding that candidate's full TRAIN and VAL caches to the
same command. Use the colour handoff filenames (`*_features.npy`,
`*_labels.npy`, `*_ids.txt`). Each run fits a fresh scaler on the candidate's
TRAIN matrix. Use the same descriptor settings across the preprocessing
comparisons and take extraction timings from the candidate's metadata.

For in-memory arrays that already match the manifests:

```python
from src.classifiers.evaluate_1nn import evaluate_1nn

accuracy, predictions = evaluate_1nn(X_train, y_train, X_val, y_val)
```

Accuracy is a fraction between 0 and 1. The evaluator applies TRAIN column
means and population standard deviations. Constant columns use a scale of 1.
It chooses the smallest Euclidean distance and uses the first TRAIN row in
manifest order for exact ties. The baseline uses TRAIN and VAL only.
