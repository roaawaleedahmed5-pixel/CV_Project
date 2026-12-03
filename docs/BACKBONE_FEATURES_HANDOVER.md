# Frozen Swin-Tiny feature handoff (Method 2)

## Scope and reused project files

This is Member 4's transformer feature block for Milestone 1. It uses `src.data_loader.load_rgb` to decode the original photographs from `data/raw/`, the committed `data/manifests/{train,val,test}.csv` and matching ID lists for row order, and `data/manifests/label_mapping.json` for the 37 zero-based breed labels. It does not use the handcrafted preprocessing recipes or their cached feature arrays. TRAIN contains 2,944 images, VAL 736, and the untouched official TEST membership 3,669. TEST features are extracted after the backbone and preparation were fixed; no TEST accuracy or model selection is performed here.

The authored implementation is `src/descriptors/backbone/backbone_descriptor.py` (one pretrained frozen extractor), `src/descriptors/backbone/extract_backbone_features.py` (manifest traversal, timing and export), `tests/test_backbone_descriptor.py`, and `notebooks/05_backbone_descriptor.ipynb`. The notebook generates exactly two figures in `results/backbone_descriptor/` and does not launch full extraction.

## Exact model and numerical input

- Model: `torchvision.models.swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)`.
- The actual pretrained checkpoint is loaded before changing only `model.head` to `torch.nn.Identity()`. Final normalisation, adaptive spatial average pooling and flattening remain in place. The model is in evaluation mode with zero trainable parameters, and inference uses `torch.inference_mode()`.
- `weights.transforms()` on original RGB uint8 pixels performs bicubic resize of the shorter side to 232 (antialias enabled), centre crop to 224 × 224, conversion to float32 [0,1], and ImageNet normalisation with mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`. The exact settings are read from the installed Torchvision preset and saved in `config.json`.
- Output: one unstandardised, unweighted, unselected float32 vector of 768 learned coordinates per photograph. Individual coordinates are not assigned semantic names. There is no augmentation, median filter, contrast enhancement, 64/96/128 handcrafted resize or per-image z-score.
- Loaded model parameter counts: 28,288,354 before head removal; 769,000 in the removed ImageNet classifier; 27,519,354 in the retained backbone. The retained float32 parameters occupy 110,077,416 bytes. The cached checkpoint file measured 113,445,839 bytes on this machine; it is not part of the repository.

The notebook's forward hooks verified `patch: (1,56,56,96)`, Swin stages `(1,56,56,96)`, `(1,28,28,192)`, `(1,14,14,384)`, `(1,7,7,768)`, final normalisation `(1,7,7,768)`, average pool `(1,768,1,1)` and flattened feature `(1,768)`. [Torchvision's weights and transforms](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.swin_t.html) and the [Swin Transformer paper](https://arxiv.org/abs/2103.14030) are references for the team report.

## Feature package for Member 5

The complete package is `features/backbone/swin_t_224/`:

| File | Meaning |
| --- | --- |
| `train_features.npy`, `val_features.npy`, `test_features.npy` | Float32 matrices, respectively `(2944,768)`, `(736,768)`, `(3669,768)`, in manifest row order. |
| `train_labels.npy`, `val_labels.npy`, `test_labels.npy` | Aligned int64 labels 0–36. |
| `train_ids.npy`, `val_ids.npy`, `test_ids.npy` | Aligned Unicode image IDs, loadable with `allow_pickle=False`. |
| `feature_dictionary.json` | 768 indexed entries, `swin_t_embedding_000` through `swin_t_embedding_767`; each describes a learned pooled coordinate, preprocessing and resolution. |
| `config.json` | Model, weights, exact preparation, extraction point, device, batch size, data sources and frozen status. |
| `timing.csv` | One row per measured batch, with preparation, input transfer, model inference, output transfer/conversion and total seconds. |
| `extraction_summary.json` | Split validation, versions, hardware, parameter counts, feature bytes and honest batch-derived timing averages. |

The script reopens all saved arrays without pickle and checks dimensions, dtype, finite values, every ID and label against the authoritative manifest, unique IDs, and dictionary coverage. It refuses to overwrite an existing destination. Smoke mode writes a separate TRAIN-only four-image package at `features/backbone/swin_t_224_smoke/`; that local folder is ignored by Git so only the complete package is shared. Smoke output must not be used for evaluation.

Member 5 should align IDs and labels against other feature blocks before any concatenation. Fit any scaling, weighting, selection or classifier using TRAIN only; use VAL for development choices. TEST is reserved for final reporting after those choices are frozen. This package contains raw Swin coordinates and no classifier predictions.

```python
from pathlib import Path
import numpy as np

folder = Path("features/backbone/swin_t_224")
X_train = np.load(folder / "train_features.npy", allow_pickle=False)
y_train = np.load(folder / "train_labels.npy", allow_pickle=False)
train_ids = np.load(folder / "train_ids.npy", allow_pickle=False)
```

## Measured extraction

The complete CPU export processed **7,349** photographs. This machine has an Intel Core i7-7820HQ at 2.90 GHz, eight logical CPUs and 17,054,613,504 bytes of physical RAM. The run used Windows, Python 3.11.9, PyTorch 2.15.0+cpu, Torchvision 0.29.2+cpu, NumPy 2.4.6 and Pillow 13.0.0.

| Split | Images | Preparation (s) | Network + finite check (s) | Total measured (s) | Batch-derived ms/image | Feature bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TRAIN | 2,944 | 16.492 | 349.230 | 365.759 | 124.239 | 9,043,968 |
| VAL | 736 | 3.945 | 86.115 | 90.072 | 122.380 | 2,260,992 |
| TEST | 3,669 | 20.948 | 438.078 | 459.075 | 125.123 | 11,271,168 |
| **All** | **7,349** | **41.385** | **873.423** | **914.906** | **124.494** | **22,576,128** |

Across all batches, input-device transfer took 0.043 seconds and output CPU conversion took 0.056 seconds; both were included in the total. The 22,576,128 feature bytes exclude `.npy` headers, labels, IDs and metadata. TRAIN, VAL and TEST produced 736, 184 and 918 measured batches, respectively. Full per-batch records and unrounded totals are in `timing.csv` and `extraction_summary.json`.

The timings exclude the initial checkpoint download, model construction, synthetic warm-up, image-file loading, package validation and disk saving. They begin with preparation of already loaded RGB arrays and end after CPU NumPy conversion. They measure batches, and the per-image averages divide each split's batch totals by its image count; they are not separately measured image times. Network timing includes a finite-output check. The CPU run used float32 and batch size 4. CPU peak memory was not measured; the summary leaves it null rather than inventing a value.

## Reproduce and verify

From `D:\GitHub_Repos\CV_Project`, use Python 3.11 and the ignored local `.venv/`. This run used PyTorch 2.15.0+cpu, Torchvision 0.29.2+cpu, NumPy 2.4.6 and Pillow 13.0.0. Install a compatible CPU PyTorch/Torchvision pair from the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). The local notebook also used Matplotlib, nbclient and ipykernel; existing colour tests needed OpenCV. No `timm` or CUDA package is required. On a fresh checkout:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pillow
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install matplotlib nbclient ipykernel opencv-python
```

```powershell
.\.venv\Scripts\python.exe -B -m unittest tests.test_backbone_descriptor -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B -m src.descriptors.backbone.extract_backbone_features --smoke --batch-size 2
.\.venv\Scripts\python.exe -B -m src.descriptors.backbone.extract_backbone_features --batch-size 4
```

The extraction CLI resolves the raw root in this order: `--raw-root`, `PET_RAW_ROOT`, then `data/raw/`. Existing packages are intentionally not overwritten; rerun to a fresh destination or remove only an identified, unwanted package first. The first model load downloads the official weight file into Torch's user cache. Do not commit the checkpoint or raw Oxford-IIIT Pet archives.

To execute the notebook, select a kernel backed by this `.venv` and run its cells from the repository root. The following commands reproduce the executed notebook programmatically:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name cv_project_venv --display-name "CV Project Python 3.11"
.\.venv\Scripts\python.exe -c "from pathlib import Path; import nbformat; from nbclient import NotebookClient; p=Path('notebooks/05_backbone_descriptor.ipynb'); n=nbformat.read(p,as_version=4); n=NotebookClient(n,timeout=600,kernel_name='cv_project_venv',resources={'metadata':{'path':str(Path.cwd())}}).execute(); nbformat.write(n,p)"
```

It creates `swin_architecture.png` from observed layer shapes and `swin_preprocessing_examples.png` from three different TRAIN breeds. The latter reverses ImageNet normalisation only for display; the network still receives the normalised tensor. The centre crop can remove parts of a photograph, as shown in the figure.

**Checks:** Three focused unit/integration tests passed; the whole repository suite passed 89 tests. The real pretrained smoke run processed four TRAIN photographs and saved finite 768-column vectors. The executed notebook verified actual stage shapes, checked real-model single versus batched extraction within tolerance, and generated both figures. All full-package arrays were reopened and checked against the current manifests and label mapping; the 768-entry dictionary and 1,838 timing batches were also verified. No classification or pet-breed accuracy is claimed.
