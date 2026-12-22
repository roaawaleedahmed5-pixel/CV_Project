# Milestone 2 — ResNet-50 Fine-Tuning (Member 1)

**Project:** Oxford-IIIT Pet breed classification  
**Development branch:** `milestone2/member1-resnet50`  
**Training implementation:** [78b7e5f](https://github.com/roaawaleedahmed5-pixel/CV_Project/commit/78b7e5fa8c8d3d024a95e0cb62ae7389c71feff8)  
**Experiment date:** 18 December 2026  
**Status:** Initial validation search completed and winning checkpoint verified. Final team comparison and TEST evaluation remain pending.

## 1. Objective and main result

Member 1 implemented and fine-tuned ImageNet-pretrained ResNet-50 for 37 pet breeds using Member 4's shared training framework. The work consisted of adapting the classification head, implementing freezing strategies, verifying the implementation, running eight initial hyperparameter trials and selecting a checkpoint using validation accuracy.

| Key result | Value |
|---|---:|
| Completed initial trials | 8/8 |
| Completed epochs across trials | 96 |
| Winning trial | 03 |
| Selected checkpoint epoch | 7 |
| Best validation accuracy | **95.5163%** |
| Correct validation predictions | 703/736 |
| Validation cross-entropy loss | 0.1600305095 |
| Winning trial training time | 439.26 s (7 min 19 s) |
| Total recorded training time | 3,357.31 s (55 min 57 s) |
| Checkpoint reproduction | Exact accuracy and loss match |
| Unit tests | 13/13 passed |

These are **validation results, not test results**. No TEST images were used in this work.

## 2. From Milestone 1 to Milestone 2

Milestone 1 represented images using fixed handcrafted descriptors (e.g., color, HOG and texture), BoVW and frozen pretrained features, followed by K-NN classification. The descriptor and classifier were separate; K-NN did not update the feature extractor.

Milestone 2 instead uses a neural network operating directly on RGB images. Both the new classifier and selected feature-extraction layers can learn through backpropagation. Transfer learning starts from existing visual knowledge rather than randomly initializing the entire network.

| Component | Milestone 1 | Milestone 2: ResNet-50 |
|---|---|---|
| Input to classifier pipeline | Extracted feature vectors | RGB images |
| Representation | Fixed descriptors | Learned convolutional features |
| Classifier | K-NN | Fully connected layer |
| Learning | Neighbor-based prediction | Cross-entropy and gradient-based optimization |
| Feature adaptation | Fixed during classification | Partial or full fine-tuning |

The shared team evaluation should compare the selected deep classifiers with the best Milestone 1 K-NN result on equivalent splits. That comparison and final TEST scoring are not part of this initial ResNet-50 search.

## 3. Model architecture

ResNet-50 is a deep convolutional neural network whose conventional depth counts 49 main-path convolutional layers and one fully connected layer. It uses residual connections to make deep representations easier to optimize.

A residual block learns a transformation F(x) and adds the shortcut representation:

```text
Input x ──> residual transformation F(x) ──┐
     └────> shortcut (identity/projection) ─┴─> addition ─> ReLU
```

The shortcut provides a direct route for information and gradients. If spatial resolution or channel count changes, a projection aligns the shortcut dimensions. This helps mitigate optimization difficulties in deep networks; it does not guarantee that gradients or overfitting problems disappear.

ResNet-50 uses bottleneck blocks consisting of a 1×1 convolution (channel reduction), 3×3 convolution (spatial feature extraction) and 1×1 convolution (channel expansion), with Batch Normalization and ReLU in the block. The 1×1 reductions make the spatial convolutions more efficient. The standard architecture has 3, 4, 6 and 3 bottleneck blocks in its four residual stages.

| Stage | Operation | Output (C × H × W) | Bottleneck blocks |
|---|---|---|---:|
| Input | Normalized RGB image | 3 × 224 × 224 | — |
| Stem | 7×7 convolution, stride 2, padding 3; BN; ReLU | 64 × 112 × 112 | — |
| Max pooling | 3×3, stride 2, padding 1 | 64 × 56 × 56 | — |
| layer1 | First residual stage | 256 × 56 × 56 | 3 |
| layer2 | Second residual stage | 512 × 28 × 28 | 4 |
| layer3 | Third residual stage | 1024 × 14 × 14 | 6 |
| layer4 | Fourth residual stage | 2048 × 7 × 7 | 3 |
| Global average pooling | Average each spatial feature map | 2048 × 1 × 1 | — |
| Flatten | Convert to feature vector | 2048 | — |
| Classification head | Dropout + Linear | 37 logits | — |

The initial convolution has 64 filters of shape 3 × 7 × 7, giving 9,408 convolution weights (bias disabled). Spatial size reduces while channels increase, allowing the network to form progressively richer features.

The original torchvision ImageNet head predicts 1,000 classes. It is replaced with:

```python
nn.Sequential(
    nn.Dropout(dropout),
    nn.Linear(2048, 37)
)
```

The head contains 2,048 × 37 + 37 = **75,813 parameters**. Dropout has no trainable parameters and is disabled (p = 0) during the initial search. The output is raw logits; softmax is not applied before PyTorch cross-entropy. The predicted class is the index of the largest logit.

## 4. Transfer learning and freezing

The backbone is initialized with `ResNet50_Weights.IMAGENET1K_V2`; the new 37-class head is randomly initialized. All eight trials independently start from these pretrained weights and a freshly initialized head, optimizer and scheduler.

The implementation supports three freezing modes:

| Stage | head_only | last_stage | full |
|---|---|---|---|
| Stem | Frozen | Frozen | Trainable |
| layer1–layer3 | Frozen | Frozen | Trainable |
| layer4 | Frozen | Trainable | Trainable |
| Classifier | Trainable | Trainable | Trainable |
| Total parameters | 23,583,845 | 23,583,845 | 23,583,845 |
| Trainable parameters | 75,813 | 15,040,549 | 23,583,845 |
| Frozen parameters | 23,508,032 | 8,543,296 | 0 |
| Trainable fraction | 0.32% | 63.77% | 100% |

Head-only mode is supported but was not included in the eight initial trials. Last-stage fine-tuning retains earlier pretrained features and adapts the highest-level representations. Full fine-tuning provides more flexibility, but involves updating every convolutional stage.

Freezing uses `requires_grad_(False)`. Batch Normalization also maintains running statistics, so freezing its parameters alone is insufficient. The `set_frozen_stages_eval()` hook restores frozen stages to evaluation mode after the shared trainer calls `model.train()`. Only trainable parameters are passed to AdamW. All stages still participate in the forward pass; freezing does not remove parameters or automatically reduce inference cost.

## 5. Data and preprocessing

The committed Milestone 1 manifests and 37-class label mapping are reused without generating a new split.

| Split | Images | Use |
|---|---:|---|
| TRAIN | 2,944 | Weight updates |
| VAL | 736 | Early stopping, checkpoint and trial selection |
| TEST | 3,669 | Reserved for final team evaluation |

The model reads original RGB pixels through the shared strict decoder, not the handcrafted feature arrays.

| Processing step | TRAIN | VAL |
|---|---|---|
| Color | RGB | RGB |
| Spatial preprocessing | Bilinear random resized crop to 224×224 (scale 0.8–1.0, aspect ratio 0.9–1.1) | Direct resize to 224×224 |
| Horizontal flip | Probability 0.5 | None |
| Rotation | ±10 degrees, bilinear | None |
| Brightness / contrast jitter | 0.15 / 0.15 | None |
| Tensor normalization | ImageNet mean and standard deviation | Same |

Augmentation strength remains 1.0 throughout the search. Unlike random TRAIN transformations, VAL preprocessing is deterministic. The shared classification dataset rejects the test split.

## 6. Shared training protocol

The team agreed to a maximum of 12 epochs after Member 4 introduced a shorter laptop profile. ResNet-50 retained the full eight-trial search while using this same per-trial budget. The baseline shared configuration originally specifies 30 epochs; the ResNet-50 CLI explicitly constructs `Protocol(epochs=12)` to enforce the agreed budget.

| Setting | Value |
|---|---|
| Batch size | 32 |
| Epoch budget | 12 maximum |
| Optimizer | AdamW |
| AdamW betas / epsilon | (0.9, 0.999) / 1e-8 |
| Loss | CrossEntropyLoss |
| Label smoothing | 0 |
| Scheduler | CosineAnnealingLR, T_max = 12 |
| Minimum learning rate | 1e-6 |
| Seed | 42 |
| Dropout | 0 |
| Precision used | CUDA automatic mixed precision (FP16 autocast and gradient scaling) |
| Early stopping | 7 consecutive epochs without strictly higher VAL accuracy |
| Checkpoint rule | Highest VAL accuracy; retain earliest checkpoint on a tie |
| Trial selection | Highest best VAL accuracy; retain earlier trial on a tie |

AdamW updates parameters using the loss gradients and applies decoupled weight decay. Learning rate controls update size; weight decay controls the strength of regularization applied by the optimizer. Cross-entropy penalizes incorrect or insufficiently confident class predictions. Cosine annealing reduces the learning rate over the training budget to allow smaller updates near convergence.

For each training batch, the shared trainer performs forward propagation, cross-entropy calculation, backpropagation and an optimizer step. After each epoch, it evaluates the complete VAL split with gradients disabled and updates the scheduler. Epoch loss and accuracy are weighted by sample count. The best checkpoint saves the state dict and model reconstruction metadata; training time includes TRAIN, VAL, scheduling, checkpointing and history writes, excluding model construction and initial weight downloads.

See [shared training protocol](MILESTONE2_TRAINING_PROTOCOL.md).

## 7. Implementation and file structure

| File | Responsibility |
|---|---|
| [resnet50.py](../src/deep_classification/models/resnet50.py) | Model wrapper, head replacement, freezing and CLI |
| [config.py](../src/deep_classification/shared/config.py) | Shared protocol and hyperparameters |
| [data.py](../src/deep_classification/shared/data.py) | Manifest-backed TRAIN/VAL dataset |
| [transforms.py](../src/deep_classification/shared/transforms.py) | Shared preprocessing and augmentation |
| [trainer.py](../src/deep_classification/shared/trainer.py) | Training, validation and checkpoint selection |
| [search.py](../src/deep_classification/shared/search.py) | Initial grid and trial selection |
| [test_resnet50.py](../tests/deep_classification/test_resnet50.py) | Architecture and CLI tests |
| [plot_resnet50_results.py](../scripts/plot_resnet50_results.py) | Generate figures from saved CSVs |

`build_resnet50()` builds a fresh model and accepts class count, freezing mode, dropout and pretrained initialization. `_loaders()` builds TRAIN and VAL loaders using the trial configuration. The CLI provides `--grid` (eight initial trials, 12 epochs each), `--single` (standalone alternative, not used in addition to the grid) and `--smoke` (four TRAIN and four VAL examples, one epoch, batch size 2).

The model-specific wrapper reuses the shared trainer and search runner instead of duplicating their logic. Milestone 1 functionality and the Swin-Tiny model were not modified by the ResNet-50 implementation.

## 8. Initial hyperparameter experiments

A 2 × 2 × 2 factorial grid explores learning rate (1e-4, 3e-5), weight decay (1e-2, 1e-3) and freeze mode (last_stage, full). All other training settings and data splits remain fixed. The goal is to compare the speed of adaptation and the value of additional feature learning within the agreed 12-epoch budget, without exceeding eight trial configurations.

### Results

| Trial | LR | Weight decay | Freeze mode | Best VAL accuracy | Saved epoch | Training time (s) |
|---|---:|---:|---|---:|---:|---:|
| 01 | 1e-4 | 1e-2 | last_stage | 95.3804% | 7 | 407.11 |
| 02 | 1e-4 | 1e-2 | full | 95.3804% | 10 | 507.41 |
| **03** | **1e-4** | **1e-3** | **last_stage** | **95.5163%** | **7** | **439.26** |
| 04 | 1e-4 | 1e-3 | full | 94.9728% | 8 | 412.24 |
| 05 | 3e-5 | 1e-2 | last_stage | 95.1087% | 6 | 390.44 |
| 06 | 3e-5 | 1e-2 | full | 94.8370% | 10 | 403.50 |
| 07 | 3e-5 | 1e-3 | last_stage | 94.9728% | 6 | 394.59 |
| 08 | 3e-5 | 1e-3 | full | 94.8370% | 10 | 402.78 |

Source: reported `search_results.csv` and the corresponding histories. All eight trials completed 12 epochs with no early stopping. Total recorded training time was 3,357.31 seconds. The best and worst results differ by five correctly classified VAL images.

![Best validation accuracy per trial](../results/deep_classification/resnet50/figures/hyperparameter_comparison.png)

*Figure 1. Best VAL accuracy for each initial configuration. The restricted vertical scale highlights the relatively small differences; it does not indicate large absolute changes.*

### Effects of individual hyperparameters

| Hyperparameter | Setting A (mean best VAL accuracy) | Setting B (mean best VAL accuracy) |
|---|---|---|
| Learning rate | 1e-4: **95.3125%** | 3e-5: 94.9389% |
| Weight decay | 1e-2: **95.1766%** | 1e-3: 95.0747% |
| Freeze mode | last_stage: **95.2446%** | full: 95.0068% |

These means summarize four configurations per setting, not repeated runs at independent seeds.

- **Learning rate:** 1e-4 exceeded 3e-5 in all four matched comparisons. This is consistent with faster adaptation within the 12-epoch budget.
- **Weight decay:** The stronger value (1e-2) performed slightly better on average, although 1e-3 appears in the best individual configuration. The effect depends on the other settings.
- **Freezing:** Last-stage fine-tuning matched or surpassed full fine-tuning in every matched comparison. It updates 36.22% fewer parameters and took an average 6.80 minutes per trial versus 7.19 minutes for full fine-tuning on this machine. Timing varies with system load and is not a direct measurement of inference speed.

![Mean best validation accuracy by hyperparameter](../results/deep_classification/resnet50/figures/hyperparameter_effects.png)

*Figure 2. Marginal effects across the factorial grid.*

![Training time by trial](../results/deep_classification/resnet50/figures/training_time_comparison.png)

*Figure 3. Recorded training time for each trial (minutes); these timings are specific to the local hardware and software.*

### Curves across all trials

![Training accuracy curves](../results/deep_classification/resnet50/figures/training_accuracy_curves.png)

![Validation accuracy curves](../results/deep_classification/resnet50/figures/validation_accuracy_curves.png)

![Training loss curves](../results/deep_classification/resnet50/figures/training_loss_curves.png)

![Validation loss curves](../results/deep_classification/resnet50/figures/validation_loss_curves.png)

*Figures 4–7. Epoch histories for all configurations. These figures allow convergence and train/VAL behavior to be compared; the selected model is determined by the predeclared VAL accuracy rule, not visual preference.*

## 9. Selected model and learning behavior

Trial 03 is the winner of the initial ResNet-50 search:

| Setting / measurement | Value |
|---|---|
| Learning rate | 1e-4 |
| Weight decay | 1e-3 |
| Freeze mode | last_stage |
| Best checkpoint | Epoch 7 |
| Training accuracy at checkpoint epoch | 99.3546% |
| Validation accuracy | **95.5163%** |
| Training loss at checkpoint epoch | 0.0310986266 |
| Validation loss | 0.1600305095 |
| Correct / incorrect VAL predictions | 703 / 33 |
| Completed epochs | 12 |
| Early stopping | Not triggered |

![Winning trial accuracy and loss curves](../results/deep_classification/resnet50/figures/best_trial_learning_curves.png)

*Figure 8. Trial 03 train/VAL learning curves; dashed line marks the selected epoch.*

| Epoch | TRAIN accuracy | VAL accuracy | TRAIN loss | VAL loss |
|---|---:|---:|---:|---:|
| 1 | 67.49% | 91.71% | 2.01462 | 0.36124 |
| 2 | 92.66% | 93.21% | 0.33608 | 0.22888 |
| 3 | 96.40% | 93.89% | 0.15078 | 0.19207 |
| 4 | 98.17% | 95.24% | 0.08888 | 0.16678 |
| 5 | 98.88% | 95.11% | 0.05645 | 0.19846 |
| 6 | 99.35% | 95.24% | 0.03735 | 0.16823 |
| **7** | **99.35%** | **95.52%** | **0.03110** | **0.16003** |
| 8 | 99.63% | 95.38% | 0.02083 | 0.16130 |
| 9 | 99.90% | 95.52% | 0.01350 | 0.15551 |
| 10 | 99.90% | 95.38% | 0.01411 | 0.15538 |
| 11 | 99.83% | 95.11% | 0.01378 | 0.16113 |
| 12 | 99.86% | 95.52% | 0.01243 | 0.15390 |

### Interpretation

Validation initially exceeds training accuracy because TRAIN images are augmented and training metrics aggregate predictions throughout weight updates, whereas VAL is evaluated after the epoch. Rapid improvements occur by epoch 4; VAL accuracy subsequently plateaus around 95%.

At epoch 7, the train/VAL accuracy gap is 3.84 percentage points; at epoch 12 it is 4.35 points. The training loss continues decreasing, but VAL accuracy does not consistently improve after epoch 7. This suggests some additional fitting to the training set, although validation loss remains stable to slightly improving rather than showing sustained deterioration. This does not establish test generalization.

Epochs 7, 9 and 12 all yield the same 703/736 correct predictions. The trainer uses a strict improvement rule, so epoch 7 remains the official checkpoint even though later tied epochs have slightly lower validation loss. Earlier informal progress tables selected different epochs when sorting ties; the saved summaries are authoritative (including Trial 01's saved epoch 7). Selection is not changed retrospectively.

![Cosine annealing learning rate schedule](../results/deep_classification/resnet50/figures/learning_rate_schedule.png)

*Figure 9. Learning rate at the start of each epoch for Trial 03, decreasing from 1e-4 to about 2.69e-6 at epoch 12. The scheduler reaches 1e-6 after the final scheduler step.*

## 10. Testing and computing environment

| Component | Observed configuration |
|---|---|
| OS | Windows, 64-bit |
| Python | 3.11.9 |
| PyTorch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| CUDA runtime | 12.8 |
| cuDNN reported version | 91900 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| VRAM | 8 GiB |
| Training data loader workers | 0 |

Verification was performed locally before and after the experiments:

| Test | Outcome |
|---|---|
| Independent model tests | All passed: freezing and BatchNorm mode, invalid settings, logits and state restoration, pretrained weight selection |
| CLI configuration test | Passed; 12 epochs, patience 7, seed 42, 37 classes, input 224, batch 32 |
| Shared and Swin integration tests | 8 passed |
| Final deep classification unit suite | **13 passed in 2.619 s** |
| Pretrained weights | Successfully loaded after initial download |
| CUDA matrix operation | Passed |
| Smoke training | Completed on CUDA AMP, 4 TRAIN/4 VAL, 1 epoch, batch 2 |
| Synthetic GPU stress check | Two batches of 32, full fine-tuning, AdamW and AMP: passed |
| Peak allocated / reserved GPU memory in stress check | 1.69 / 1.93 GiB |
| Eight official training trials | Completed on the chosen GPU |
| Dependency consistency | pip check: no broken requirements |

The tiny smoke run and synthetic stress test are diagnostics, not accuracy experiments. An interrupted startup created a configuration file but no recorded epochs or checkpoint; that directory is kept separate from the official grid. A transient SymPy import failure passed on subsequent checks and tests (root cause not established). The shared trainer also emitted a nonblocking GradScaler deprecation warning.

## 11. Checkpoint verification and handoff

The winning checkpoint is:

```text
results/deep_classification/resnet50/initial_search/trial_03/best_model.pt
```

The state dict was strictly loaded into a reconstructed ResNet-50 without downloading pretrained weights, and a CUDA forward pass produced finite logits of shape (2, 37). The same shared VAL dataset, deterministic transformation, batch size 32 and evaluation function were used to independently reproduce its metrics without updating weights.

| Verification | Recorded | Reproduced |
|---|---:|---:|
| VAL samples | 736 | 736 |
| Correct predictions | 703 | 703 |
| VAL accuracy | 0.9551630434782609 | 0.9551630434782609 |
| VAL cross-entropy | 0.1600305094667103 | 0.1600305094667103 |

Both comparisons passed exactly. The checkpoint's measured file size is approximately 90.27 MiB, as are the other seven checkpoints. The FP32 parameter tensors alone occupy approximately 89.97 MiB (23,583,845 × 4 bytes); checkpoint file size additionally includes buffers and serialization metadata. These are distinct measurements. Inference time was not measured here.

**SHA-256:**

```text
89da22e56a1bf83c3733385eb0544ea34b2b99479e324283db76edc767baa661
```

The recipient can verify the transferred file in PowerShell using `Get-FileHash <checkpoint-path> -Algorithm SHA256` and compare the hash above.

### Reconstruct the selected model

Run from the repository root with the transferred checkpoint available at the expected path:

```python
import torch
from src.deep_classification.models.resnet50 import build_resnet50

saved = torch.load(
    "results/deep_classification/resnet50/initial_search/trial_03/best_model.pt",
    map_location="cpu", weights_only=True
)
model = build_resnet50(
    num_classes=saved["num_classes"],
    freeze_mode=saved["freeze_mode"],
    dropout=saved["dropout"],
    pretrained=False
)
model.load_state_dict(saved["state_dict"], strict=True)
model.eval()
```

Member 5 should receive the configurations, histories, summaries and checkpoints needed for per-trial parameter/size and inference timing reports; the selected Trial 03 checkpoint is the primary handoff for classifier comparison. Use the same label mapping and equivalent evaluation methodology. Checkpoint files are intentionally ignored by ordinary Git tracking and must be transferred separately through an agreed channel. The final comparison with the other classifiers and the best Milestone 1 K-NN result, macro-F1, confusion matrices and final TEST evaluation remain team evaluation tasks. Only the winning architecture across the three models should proceed to the later winner-only random search according to the team plan.

## 12. Reproduction and artifacts

From the repository root on Windows, using the project virtual environment and installed dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip check
python -m unittest discover -s tests/deep_classification -p "test_*.py" -v
# If necessary, PET_RAW_ROOT must point to the folder containing images/.
# Diagnostic only:
python -m src.deep_classification.models.resnet50 --smoke --output-root results/deep_classification/resnet50/reproduction_smoke
# Reproduction on a fresh output path only; do not add more official trials:
# python -u -m src.deep_classification.models.resnet50 --grid --output-root <new-output-root>
python scripts/plot_resnet50_results.py
```

The official grid has already been run. Do not rerun it as an additional model-selection experiment. A fresh output path is needed for diagnostic reproduction because the trainer refuses to overwrite existing directories. The exact CUDA environment may differ on another device; deterministic settings and seed are held fixed, but identical numerical results are not guaranteed across hardware.

### Result locations

| Artifact | Location relative to repository root |
|---|---|
| [Search results](../results/deep_classification/resnet50/initial_search/search_results.csv) | initial_search/search_results.csv |
| [Winner metadata](../results/deep_classification/resnet50/initial_search/best_trial.json) | initial_search/best_trial.json |
| [Trial 03 history](../results/deep_classification/resnet50/initial_search/trial_03/history.csv) | initial_search/trial_03/history.csv |
| [Trial 03 summary](../results/deep_classification/resnet50/initial_search/trial_03/summary.json) | initial_search/trial_03/summary.json |
| [Verification evidence](../results/deep_classification/resnet50/verification/best_checkpoint_verification.json) | verification/best_checkpoint_verification.json |
| Figures | figures/ (nine PNGs) |
| Per-trial files | initial_search/trial_01 through trial_08: config.json, history.csv, summary.json, best_model.pt |

All result locations are under `results/deep_classification/resnet50/`. The local artifact checks confirmed eight complete trial folders and nine generated figures. At documentation creation, the local results and plotting script still need to be committed; relative links will resolve on GitHub after this upload. The images have been generated successfully but not independently visually reviewed for this document.

## 13. Limitations and conclusion

The results show strong validation performance for all eight configurations (94.84–95.52%). Last-stage fine-tuning with LR 1e-4 and weight decay 1e-3 provides the best observed validation performance with fewer trainable parameters than full fine-tuning.

The search used one seed and one validation split; small differences (one to five images) do not establish statistical significance. Validation was used to select the checkpoint and trial, so it is not an independent final performance estimate. The shared epoch budget is fixed at 12, but Swin-Tiny's laptop profile explores only two configurations versus ResNet-50's eight; compare the matching last-stage configurations (ResNet trials 01 and 05) separately and disclose unequal search budgets when comparing best results. Hardware and precision differ across team members, which also limits direct training-time comparisons. Final parameter and model-size reporting according to the team convention, inference timing, classifier and K-NN comparisons, and final TEST evaluation are pending.

The initial Member 1 model has been implemented, trained and verified. The selected checkpoint exactly reproduces its recorded VAL metrics. The remaining steps are repository publication of local artifacts and transfer to Member 5, followed by the team-level comparison. No further initial hyperparameter trials or TEST access are needed.
