# Milestone 2 classification training protocol

This is Member 4's shared training framework and Swin-Tiny integration. It is ready for ResNet-50 and ConvNeXt-Tiny owners to use. It does not contain final classifier comparisons, TEST scoring, or segmentation. The project brief requires three ImageNet-pretrained classifiers and one common augmentation, loss, optimizer type, epoch budget, and VAL stopping rule.

## Data and ownership

`shared/data.py` reads the committed `data/manifests/train.csv` and `val.csv`, checks their matching ID lists and 37-label mapping, and uses the existing strict `src.data_loader.load_rgb` decoder. It deliberately rejects `test`. Expected sizes are TRAIN 2,944 and VAL 736; the reserved TEST set has 3,669. Set `PET_RAW_ROOT` to a directory containing `images/` if the dataset is outside `data/raw/`.

`shared/transforms.py` converts to RGB and applies ImageNet normalization. TRAIN uses a bilinear random resized crop to 224 with scale 0.8–1.0 and ratio 0.9–1.1, horizontal flip at 0.5, bilinear rotation within 10 degrees, then brightness and contrast jitter at 0.15. VAL directly resizes to 224 × 224, then normalizes. `augmentation_strength=1.0` is exactly this default; the knob exists for later winner tuning. Unlike the Milestone 1 frozen Swin feature extractor, VAL uses direct resize instead of the pretrained preset's shorter-side resize and center crop. This is a new shared classifier protocol, not a change to Milestone 1.

`shared/config.py` separates fixed `Protocol` fields from `Hyperparameters`. Defaults are 37 classes, 224 × 224, 30 epochs, patience 7, seed 42, cross entropy, AdamW, cosine annealing with `eta_min=1e-6`, and CUDA mixed precision when available. The default hyperparameters are learning rate `1e-4`, weight decay `1e-2`, batch 32, last-stage tuning, dropout 0, label smoothing 0, and augmentation strength 1. The seven hyperparameter fields are available for a later winner-only random search; ranges and sampling are intentionally undecided. If batch 32 is infeasible, agree on batch 16 for **all** classifiers and their corresponding trials before running them; the code does not silently change batch size.

`shared/utils.py` seeds Python, NumPy, PyTorch, CUDA and DataLoader workers/generators. Deterministic cuDNN settings are enabled, but exact GPU repeatability can still vary with hardware, driver and PyTorch operations. `shared/trainer.py` trains with raw logits and integer labels; loss and accuracy are weighted by the number of images in each batch. It optimizes trainable parameters only, uses AdamW betas `(0.9, 0.999)` and epsilon `1e-8`, and steps the cosine scheduler once after every epoch. Strictly higher VAL accuracy replaces the checkpoint. Equal accuracy keeps the earlier checkpoint. Seven consecutive non-improving epochs stop training. The model's `set_frozen_stages_eval()` hook runs after `train()` so frozen stochastic layers remain in evaluation mode. CUDA uses autocast and gradient scaling; CPU uses full precision.

`shared/search.py` runs the following eight initial trials in order, using a fresh seed, pretrained model, head, optimizer, scheduler and early-stop state for each. Only learning rate, weight decay and freeze mode change. The highest best VAL accuracy wins; a tie chooses the earlier trial. Each classifier owner may invoke this runner once for their architecture. These are initial trials, not the later random search of at most 30 trials for the best classifier across all three.

| Trial | Learning rate | Weight decay | Freeze mode |
| --- | ---: | ---: | --- |
| 01 | 1e-4 | 1e-2 | last_stage |
| 02 | 1e-4 | 1e-2 | full |
| 03 | 1e-4 | 1e-3 | last_stage |
| 04 | 1e-4 | 1e-3 | full |
| 05 | 3e-5 | 1e-2 | last_stage |
| 06 | 3e-5 | 1e-2 | full |
| 07 | 3e-5 | 1e-3 | last_stage |
| 08 | 3e-5 | 1e-3 | full |

### Laptop profile

The local computer has an NVIDIA GeForce 930MX with 2 GB VRAM and a CPU-only PyTorch installation. Use `--laptop-grid` for a CPU run within a roughly five- to six-hour Swin budget. It uses **all 2,944 TRAIN and 736 VAL images**, 224 × 224 input, batch 32, the same augmentation/loss/AdamW/VAL rule and seed, but caps each trial at **12 epochs**. It runs two fresh `last_stage` trials: `(lr=1e-4, weight_decay=1e-2)` and `(lr=3e-5, weight_decay=1e-2)`. This is a real fine-tuning search, not a smoke run. It omits full-backbone tuning and holds weight decay fixed to spend the limited time comparing learning rates. The course allows at most eight initial trials per model, so two is within its limit.

A local timing check with the real pretrained Swin, actual transforms, 128 TRAIN and 32 VAL images, batch 32 and one epoch took **30.2 seconds on CPU**. The full splits contain exactly 23 times as many images at the same 4:1 ratio, suggesting about **11.6 minutes per epoch** and **4.6 hours for two 12-epoch trials**. This is an estimate, not a completed experiment or a guaranteed wall time; image sizes, other laptop activity and checkpoint writes can change it. Keep the original eight-trial profile available if more compute becomes available. For a fair three-classifier comparison, all owners must agree to the same 12-epoch budget and seven-epoch stopping rule before their real runs. Do not compare a laptop-profile Swin result directly against another model trained for 30 epochs as if the budgets matched.

## Swin-Tiny and commands

`models/swin_tiny.py` loads `Swin_T_Weights.IMAGENET1K_V1` and replaces the 1,000-class head with optional dropout followed by a new 768-to-37 linear layer. `head_only` trains the new head; `last_stage` trains the last patch merge, last transformer blocks, terminal normalization and head; `full` trains the entire model. The older frozen embedding extractor under `src/descriptors/backbone/` is untouched. These runs use original image pixels rather than cached features.

From the repository root, with the project virtual environment and dataset installed:

```powershell
# Laptop CPU profile: two full-data, at-most-12-epoch trials.
# Saves under .../swin_tiny/laptop_search/trial_01/ and trial_02/.
.\.venv\Scripts\python.exe -m src.deep_classification.models.swin_tiny --laptop-grid

# After those two trials, run the six missing original-grid settings at the same
# 12-epoch budget. The existing laptop_search outputs are not rerun or overwritten.
foreach ($trial in 2,3,4,6,7,8) {
    .\.venv\Scripts\python.exe -m src.deep_classification.models.swin_tiny --laptop-trial $trial
    if ($LASTEXITCODE -ne 0) { throw "Swin trial $trial failed; stop and inspect its output." }
}

# Wiring check only: four TRAIN and four VAL images, one epoch, batch 2.
.\.venv\Scripts\python.exe -m src.deep_classification.models.swin_tiny --smoke

# Original protocol, for a machine with more compute: eight initial trials.
.\.venv\Scripts\python.exe -m src.deep_classification.models.swin_tiny --grid

# One standalone default trial, if running it instead of a grid.
.\.venv\Scripts\python.exe -m src.deep_classification.models.swin_tiny --single
```

Use either the original `--grid` or the laptop profile with its six-trial continuation; do not run `--single` before a grid, since it duplicates a trial. Options include `--raw-root`, `--manifest-dir`, `--output-root`, `--workers`, and `--batch-size` (32 or the agreed 16). Each output directory must be new; existing runs are never overwritten. The smoke directory is ignored by Git. Full checkpoints are ignored by Git; share their paths or transfer them separately. A CPU Swin run may take substantial time. The smoke check is **not** an experiment or an accuracy estimate.

For the laptop continuation, the original eight-grid trial 01 is `laptop_search/trial_01`, and original trial 05 is `laptop_search/trial_02`. The six new runs use their original grid numbers under `laptop_remaining_search/trial_02`, `03`, `04`, `06`, `07`, and `08`. All eight use 12 epochs, but each starts from fresh pretrained weights. The continuation calls the same shared `train_model`; only learning rate, weight decay, and freeze mode follow the original grid. If a run stops, rerun only unfinished trial numbers. Existing trial directories are protected against overwrite; an interrupted trial with a directory must be inspected before rerunning it. Compare all eight `summary.json` files by best VAL accuracy, breaking a tie by original grid trial number.

## Teammate integration

Implement a model factory that accepts `TrainingConfig`, returns a fresh ImageNet-pretrained model with a 37-class head, applies `config.hyperparameters.freeze_mode`, and optionally exposes `set_frozen_stages_eval()`. The trainer knows no architecture-specific layer names. Member 1 maps ResNet-50's `layer4`; Member 5 maps ConvNeXt-Tiny's final stage. Put those models in separate owner files.

```python
from pathlib import Path
from src.deep_classification.shared.config import TrainingConfig
from src.deep_classification.shared.data import PetClassificationDataset
from src.deep_classification.shared.search import run_initial_search
from src.deep_classification.shared.trainer import train_model
from src.deep_classification.shared.transforms import train_transform, val_transform
from src.deep_classification.shared.utils import make_loader, seed_everything

config = TrainingConfig("your_model", Path("results/deep_classification/your_model/single_trial"))
seed_everything(config.protocol.seed)
train = PetClassificationDataset("train", "data/raw", "data/manifests", train_transform())
val = PetClassificationDataset("val", "data/raw", "data/manifests", val_transform())
train_loader = make_loader(train, config.hyperparameters.batch_size, True, config.protocol.seed)
val_loader = make_loader(val, config.hyperparameters.batch_size, False, config.protocol.seed)
model = your_model_factory(config)
summary = train_model(model, train_loader, val_loader, config)

# For the grid, pass factories that each accept the trial config:
# run_initial_search(your_model_factory, your_loader_factory, grid_config)
```

The loader factory must build fresh TRAIN and VAL loaders from the given trial config, including batch size, augmentation strength and seed. It must never open TEST. Keep `config.model_name` stable for reconstruction.

## Artifacts and handoff

Every completed trial contains `config.json`, `history.csv`, `best_model.pt` and `summary.json`. History accuracy is a fraction from 0 to 1 and the learning rate is the value used during that epoch. Epoch duration and total training duration use a monotonic clock with CUDA synchronization. Total training time includes training, VAL, scheduler steps, checkpointing and history writes; it excludes model construction, weight downloads and separate evaluation. The checkpoint contains a state dict and reconstruction metadata, not a pickled model. The search root adds `search_results.csv` and `best_trial.json`. Failed trials have a failure summary and are excluded from winner selection. An interrupted trial is marked separately.

To load the selected Swin checkpoint:

```python
import torch
from src.deep_classification.models.swin_tiny import build_swin_tiny

saved = torch.load("results/deep_classification/swin_tiny/single_trial/best_model.pt",
                   map_location="cpu", weights_only=True)
model = build_swin_tiny(saved["num_classes"], saved["freeze_mode"], saved["dropout"],
                        pretrained=False)
model.load_state_dict(saved["state_dict"])
model.eval()
```

Training loads official weights before replacing the head; this may download them if they are not cached. Reconstruction with `pretrained=False` initializes the same structure locally, then the full state dict restores all fine-tuned parameters. Member 5 owns macro-F1, confusion matrices, parameter and model size, inference timing, classifier comparisons and final TEST evaluation. The owner of the best classifier on VAL leads the later random search. TEST should be evaluated only after all choices are frozen.
