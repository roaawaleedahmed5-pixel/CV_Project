# Member 2 · U-Net validation experiments E, F and G

**Final-model update.** Trial F has now completed TEST evaluation with 83.01% mean IoU and 89.74% pet IoU. See [the current final results and updated Member 3 comparison](MEMBER2_FINAL.md). The study record below preserves its original experiment chronology and scores.

[Report supplement](../report/Member2_Validation_EFG.pdf) · [Best epochs](../results/semantic_round3/validation.csv) · [Full log](../results/semantic_round3/epochs.csv) · [Curves](../results/semantic_round3/curves.png) · [Matched examples](../results/semantic_round3/val_examples.png) · [Selected architecture](../results/semantic_round3/architecture_F.png)

**Trial F won at epoch 12.** Its validation mean IoU was 82.25% on the fixed 736 images, up 1.04 percentage points from trial D and 4.90 points from the initial 77.35% validation result using unrounded values. The 83% stretch goal was not reached.

| Trial | Main change vs D | Peak epoch | VAL mean IoU | VAL border IoU |
|---|---|---:|---:|---:|
| D | Previous ResNet-34 checkpoint | 10 | 81.21% | 60.09% |
| E | Full-resolution decoder | 10 | 81.17% | 60.01% |
| F | ResNet-50 and two learning rates | 12 | 82.25% | 62.12% |
| G | Wider scale range and milder border weight | 12 | 81.07% | 59.79% |

Only the first study has an official TEST result. Its original 77.69% TEST mean IoU, 85.04% TEST pet IoU and Member 3 masks belong together. All later trials used TRAIN and VAL after that evaluation. Keep this evidence separate from Table 2.2's TEST row. Do not attribute the old TEST score to F.

## Oral assessment

I compared three ways to improve segmentation. E restored the full resolution before making its decision. It scored about the same as D. In F I used a deeper pretrained encoder and let new layers learn eight times faster than the encoder. The combined change gave the highest validation overlap. F's gains over D were 0.66 points for pet, 0.44 for background and 2.02 for border. Several factors changed together, so I cannot isolate the effect of encoder depth. In G I adjusted how often the model saw larger and smaller pets and reduced the penalty for border mistakes. That combination did not beat D.

Border precision increased from 72.32% in D to 75.10% in F. Recall shifted from 78.04% to 78.22%. F made fewer false border predictions, including the stray line below the cat in the second example. Median inference rose from 1.36 to 1.95 ms per image in batches. The middle 95% of paired resampled differences ran from +0.79 to +1.30 points.

## Training protocol

Each trial reset seed 42 and started from torchvision ImageNet weights. The shared training code used 2,944 TRAIN images at 256 × 256, batch 16, AdamW with weight decay 0.01, bfloat16 autocast, a cosine schedule toward 5% of each initial rate and a 12-epoch cap. Validation used unweighted cross-entropy, no augmentation and pooled pixel counts. Every trial completed all epochs without activating the three-epoch patience rule. The highest VAL mean IoU across D, E, F and G won. Each saved state reproduced its confusion matrix across the full VAL split.

- **D and E** used a ResNet-34 V1 encoder, learning rate 0.0001 and the same training transforms. E adds a block that doubles the spatial resolution of the last decoder features, joins normalized RGB, then applies two 3 × 3 convolutions at 256 × 256 before the class head.
- **F** uses ResNet-50 V2 weights with a trainable encoder at 0.00005 and new layers at 0.0004. Four 1 × 1 projections reduce the channel widths for the U-Net decoder. The output head has three channels followed by bilinear upsampling. All 26,237,795 parameters were trainable. Training through epoch 12 took 274.97 seconds on an RTX 4050 Laptop GPU.
- **G** uses D's model and rate. The TRAIN border weight drops from 1.508 to 1.322, using exponents 0.25 and 0.17 on the background-to-border pixel count ratio. Pet and background weights stay at 1.185 and 1. G samples a square window of side 68–118% of the photo with probability 80%, reflecting pixels outside the frame. Other trials use 82–100% with probability 60%. RGB uses bilinear sampling, masks use nearest neighbour. All models share paired horizontal flips and RGB brightness and contrast changes.

## Evidence and reproduction

The table in validation.csv uses fractions for scores. The final three columns give percentage-point differences from D and descriptive 2.5th and 97.5th percentiles from 2,000 paired resamples of the 736 VAL images. Each draw pools confusion counts before computing IoUs. These ranges only describe image sampling for the chosen checkpoints. They exclude training variation and selection effects. The per-image file uses blank IoU for an empty union.

The ms_per_image column is the raw time at the chosen epoch. For fairer comparison use median_ms_per_image from three new complete passes after one warm-up. The timer covers normalization, inference and argmax with CUDA synchronization on device-resident data. It excludes transfers, loading and metric calculation. Train times include augmentation, optimization and metric collection and exclude validation, smoke checks and checkpoint I/O. The original D training time is historical.

In the worktree, reuse the verified TRAIN/VAL cache, the original data_checks.json, and the previous D checkpoint and logs. The best model ZIP includes the winning weights, code and records. It omits raw data, caches and the other three checkpoints, which remain in the local worktree. Use a fresh directory for a new run.

~~~powershell
Set-Location 'C:\Users\user\Documents\CV-Member2\semantic'
python -m unittest discover -s tests -p 'test_semantic*.py' -v
$env:PET_SEG_ROUND3 = '.cache/efg-' + (Get-Date -Format yyyyMMdd-HHmmss)
python -m src.semantic.round3
python -m src.semantic.round3_report
~~~

Load the saved state dict for F without downloading pretrained weights.

~~~python
from pathlib import Path
from src.semantic.train import restore
model = restore(Path("results/semantic_round3/F.pt"), depth=50)
~~~

For each input, use RGB, bilinear resizing to 256 × 256, scaling to [0,1] and ImageNet normalization. Apply argmax across the three output channels in pet, background, border order.
