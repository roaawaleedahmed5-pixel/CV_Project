# Table 2.1 · Milestone 2 classifier comparison

All TEST scores cover the same 3,669 official Oxford-IIIT Pet images. Each Milestone 2 row uses the checkpoint selected by validation accuracy after the initial eight trials. ConvNeXt-Tiny won model selection on VAL. The winner-only tuned checkpoint is reported in Table 2.4.

| Classifier | Selected trial | VAL accuracy | TEST accuracy | TEST macro-F1 | Correct | Parameters | Size | Training time | CPU forward time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Milestone 1 frozen Swin + cosine 5-NN | K=5 | 91.03% | 90.57% | 90.35% | 3,323 | 27,519,354 | 113.60 MiB | No weight fitting | See timing notes |
| ResNet-50 | trial_03 | 95.52% | 92.75% | 92.58% | 3,403 | 23,583,845 | 90.27 MiB | 7.32 min | 94.87 ms/image |
| Swin-Tiny | trial_01 | 95.92% | 93.76% | 93.61% | 3,440 | 27,547,807 | 105.37 MiB | 438.62 min | 120.66 ms/image |
| ConvNeXt-Tiny | trial_02 | 96.74% | 93.79% | 93.67% | 3,441 | 27,848,581 | 106.30 MiB | 7.71 min | 93.13 ms/image |

ConvNeXt-Tiny had the highest recorded TEST accuracy in Table 2.1 at 93.79%. The frozen K-NN baseline reached 90.57%. TEST scores are independent of the VAL model selection.

The three deep timing measurements are float32 forward passes on the same Ryzen 7 7730U CPU with batch size 16 and four PyTorch threads. Training times refer to the selected trial and include its epoch-level validation. The source runs used different hardware, so the training durations describe the individual runs.

The Milestone 1 size is the frozen backbone parameter payload plus the cached TRAIN feature payload. Deep model sizes are complete checkpoint files. The legacy K-NN timing evidence measures feature extraction on TEST at 125.12 ms/image and cached voting on VAL at 0.481 ms/image. These measurements used different timing boundaries from the deep forward passes.

[Machine-readable table](../results/deep_classification/table_2_1_classifiers.csv)

## Confusion matrices

- [Milestone 1 frozen Swin + cosine 5-NN TEST confusion counts](../results/member5_final/c21/confusion/backbone_test_5nn.csv)
- [ResNet-50 TEST confusion counts](../results/deep_classification/resnet50/official_test/confusion.csv)
- [Swin-Tiny TEST confusion counts](../results/deep_classification/swin_tiny/official_test/confusion.csv)
- [ConvNeXt-Tiny TEST confusion counts](../results/deep_classification/convnext_tiny/run_20261219_174025/official_test/confusion.csv)

[Combined TEST confusion figure](../results/deep_classification/table_2_1_test_confusions.svg)
