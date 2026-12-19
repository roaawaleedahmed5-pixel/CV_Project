# Milestone 2 Member 5 ? ConvNeXt-Tiny

Member 5 implemented the model and GPU runner and checked the returned evidence. Member 1 ran the smoke check and eight initial trials on an NVIDIA GeForce RTX 4060 Laptop GPU using PyTorch 2.11.0+cu128 and CUDA AMP. Trial 02 was selected with **96.74% validation accuracy (712 of 736)** at epoch 10. Trial 04 tied it, and the shared runner retains the earlier trial.

## Model and protocol

The model takes a 224 ? 224 RGB input and outputs 37 breed logits. Torchvision ImageNet weights initialize the feature stages and classifier normalization. A new linear projection maps 768 features to 37 classes. In last-stage mode, the final downsampling layer, final ConvNeXt stage and classifier train. In full mode, the entire model trains. The selected run uses full fine-tuning and zero dropout.

```mermaid
flowchart TD
    A["RGB image ? 3 ? 224 ? 224"] --> B["Pretrained stem and stage 1 ? 96 ? 56 ? 56"]
    B --> C["Pretrained stage 2 ? 192 ? 28 ? 28"]
    C --> D["Pretrained stage 3 ? 384 ? 14 ? 14"]
    D --> E["Pretrained stage 4 ? 768 ? 7 ? 7"]
    E --> F["Global average pooling and pretrained normalization ? 768"]
    F --> G["New linear head ? 37 breed logits"]
```

The shared trainer used the fixed 2,944 TRAIN and 736 VAL images, shared augmentation and ImageNet normalization, AdamW, cross-entropy, cosine learning-rate scheduling, batch size 32, seed 42, and a 12-epoch budget with patience 7. All eight trials completed 12 epochs. Their recorded durations total **59.7 minutes** and include training and epoch-level validation. Model setup and weight downloads are outside the timer.

## Initial validation trials

| Trial | Learning rate | Weight decay | Fine-tuning | Best epoch | VAL accuracy | Run time |
|---|---:|---:|---|---:|---:|---:|
| 01 | 0.0001 | 0.01 | last stage | 7 | 96.33% | 415.8 s |
| 02 | 0.0001 | 0.01 | full | 10 | 96.74% | 462.7 s |
| 03 | 0.0001 | 0.001 | last stage | 7 | 96.33% | 400.4 s |
| 04 | 0.0001 | 0.001 | full | 10 | 96.74% | 446.8 s |
| 05 | 3e-05 | 0.01 | last stage | 8 | 95.38% | 394.4 s |
| 06 | 3e-05 | 0.01 | full | 12 | 96.20% | 509.5 s |
| 07 | 3e-05 | 0.001 | last stage | 8 | 95.38% | 495.4 s |
| 08 | 3e-05 | 0.001 | full | 12 | 96.20% | 459.2 s |

[Trial accuracy plot](../results/deep_classification/convnext_tiny/run_20261219_174025/initial_grid_validation.svg) ? [Selected run learning curves](../results/deep_classification/convnext_tiny/run_20261219_174025/trial_02_learning_curves.svg)

Trial 02 used a learning rate of 0.0001 and weight decay of 0.01. The dashed line in the learning curves marks the selected epoch. Two settings reached the same peak validation accuracy, so the record supports the shared tie rule as the reason trial 02 was selected.

## Independent checkpoint verification

The reloaded checkpoint scored **96.74% accuracy** and **96.74% macro-F1** on the full 736-image VAL split. The CPU float32 verification matched the GPU training run's accuracy. Macro-F1 gives equal weight to each breed's F1 score. The checkpoint contains **27,848,581 parameters** and is **106.30 MiB** on disk. The latter measures the complete checkpoint file.

[Verification summary](../results/deep_classification/convnext_tiny/run_20261219_174025/verification/checkpoint_val.json) ? [Per-image predictions](../results/deep_classification/convnext_tiny/run_20261219_174025/verification/val_predictions.csv) ? [Confusion counts](../results/deep_classification/convnext_tiny/run_20261219_174025/verification/val_confusion.csv). Matrix rows are actual labels and columns are predicted labels, in manifest label order.

## Evidence and handoff

- [Returned trial evidence](../results/deep_classification/convnext_tiny/run_20261219_174025) includes the smoke summary, runtime details, history for each trial, grid log, and selected configuration. The original absolute paths record Member 1's machine.
- The winning checkpoint is stored locally at `initial_search/trial_02/best_model.pt` inside the returned run. The checkpoint is Git-ignored.
- This handoff covers ConvNeXt's initial TRAIN/VAL stage. Team ranking, winner-only tuning, and official TEST evaluation are later stages.
