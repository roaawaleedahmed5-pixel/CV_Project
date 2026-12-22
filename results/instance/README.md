# Instance segmentation results (Member 3, Mask R-CNN R50-FPN)

Code: `src/instance/`. Every file here is written by a script; don't edit them by hand.

```
results/instance/
├── README.md               this file
├── train_targets.png       sanity check: TRAIN targets, original + flipped   (show_targets.py)
├── smoke/                  pipeline checks on the dev laptop (RTX 3050 4 GB)   (smoke.py, memory_probe.py)
│   └── rtx4060/            the same checks on the training laptop (RTX 4060 8 GB)
├── runs/
│   ├── lr_0.0025/          run 1: config.json, history.csv (per epoch), summary.json, curves.png   (train.py)
│   └── lr_0.005/           run 2: same files
├── table_2_3.csv           every VAL (lr, epoch) tried; the chosen row is marked   (select.py)
├── selected.json           the frozen choice + checkpoint SHA-256                  (select.py)
├── val_curves.png          VAL mask AP and TRAIN loss of both runs                 (select.py)
├── test.json               the single TEST evaluation (final_test.py, run once)
├── report/                 M3_*.png figures of the report section   (report_figures.py)
├── paired_final/           MAIN comparison: Mask R-CNN vs Member 2's FINAL U-Net (ResNet-50, trial F)
│   ├── per_image.csv                          every photo's intersection, union, IoU for all 3 models (paired_final.py)
│   ├── summary.json                           pooled/mean/median IoU, wins, bootstrap 95% CI, Wilcoxon
│   └── examples.png / extremes.png            fixed example photos; largest wins each way (figures.py)
└── paired/                 historical: comparison with the ORIGINAL U-Net (ResNet-18)
    ├── paired_iou.csv / paired_summary.json   pooled + mean per-image pet IoU   (src.semantic.paired)
    ├── paired_per_image.csv                   every photo's IoU for both models
    ├── paired_examples.png                    the 4 pre-registered example photos
    ├── paired_stats.json                      wins, bootstrap 95% CI, Wilcoxon test
    ├── extremes.png / detections.png          failure/success cases, instance output (src.instance.figures)
    ├── member3_settings.json                  the settings the comparison checked
    └── export_box_clip.json                   post-TEST format fix (box edges clipped by < 0.0001 px)
```

## Checkpoints are not in Git

Model weights are 176 MB each, over GitHub's 100 MB file limit, so they are git-ignored
(`.cache/` and `results/instance/**/*.pt`). They live in the shared Drive and locally at:

| file | what | SHA-256 (must match) |
|---|---|---|
| `.cache/instance/runs/lr_0.0025/best.pt` | run 1, epoch 10 | `2df7c79d…33a47fc` (`runs/lr_0.0025/summary.json`) |
| `.cache/instance/runs/lr_0.005/best.pt`  | run 2, epoch 10 | `5703580f…31af67be` (`runs/lr_0.005/summary.json`) |
| `.cache/instance/selected.pt`            | copy of the selected one | `selected.json` |

To rebuild on a new machine: put the two `best.pt` files at those paths, then run
`python -m src.instance.select`. It refuses if a hash doesn't match.

## Machines

- Training (both runs): RTX 4060 Laptop 8 GB, Python 3.11.9, torch 2.11.0+cu128.
- Selection and TEST: RTX 3050 Laptop 4 GB, same Python/torch versions.
