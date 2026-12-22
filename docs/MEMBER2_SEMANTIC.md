# Member 2 · Oxford-IIIT Pet semantic segmentation

**Final-model update.** Trial F has now completed TEST evaluation with 83.01% mean IoU and 89.74% pet IoU. See [the current final results and updated Member 3 comparison](MEMBER2_FINAL.md). The study record below preserves its original experiment chronology and scores.

**Result.** The chosen U-Net achieved 77.69% TEST mean IoU. All ten VAL settings and the single TEST evaluation are complete. Member 3's detections and confirmation of the paired settings are still needed. No Mask R-CNN score has been estimated.

[Table 2.2](../results/semantic/table_2_2.csv) · [Report section](../report/Member2_Semantic_Segmentation.pdf) · [Architecture](../results/semantic/architecture.png) · [Inputs](../results/semantic/overlays.png) · [Predictions](../results/semantic/predictions.png) · [Curves](../results/semantic/learning_curves.png) · [Cost and errors](../results/semantic/cost_confusion.png)

| Split | Images | Mean IoU | Pet | Background | Border | Pixel accuracy | Inference |
|---|---:|---:|---:|---:|---:|---:|---:|
| VAL | 736 | 77.35% | 85.78% | 92.37% | 53.88% | 91.91% | 0.987 s |
| TEST | 3,669 | 77.69% | 85.04% | 92.19% | 55.83% | 91.84% | 5.936 s |

The CSV uses fractions, seconds and milliseconds per image. The selected rows share one checkpoint. Do not add the cumulative training times. Each rate ran once for five epochs with a VAL measurement after every epoch. The smoke check is separate.

## Oral assessment

- **What did I build?** A network that gives each pixel three scores. ResNet-18 learns what the photo contains. The decoder restores spatial resolution. Skip connections bring back edges and texture from earlier layers. The largest score gives the predicted label.
- **What did I train?** The ImageNet-1K V1 encoder (11,176,512 parameters), four new decoder blocks (1,335,104) and new 1×1 head (99). All 12,511,715 parameters were trainable. The head produces three channels at 128×128. Bilinear upsampling gives a batch of N×3×256×256 scores for pixel-wise cross-entropy.
- **How did I keep masks aligned?** I checked both file stems and original dimensions. I resized each full RGB photo with bilinear interpolation and each indexed trimap with nearest neighbour. Labels are categories, so averaging them would create false classes. A single random decision flips the combined four-channel image and mask together during TRAIN only.
- **How did I choose the model?** I reset the seed and pretrained starting point for each rate. At 0.0003, epoch 3 reached 77.35% VAL mean IoU. Two more epochs reduced it to 76.28% while TRAIN loss fell. At 0.001 the best was 75.00% at epoch 5. We selected the highest VAL mean IoU, breaking ties by first occurrence, and froze this choice before TEST. This was a two-rate, single-seed study.
- **Why report both measures?** Pixel accuracy counts correct pixels. Background covers about 58% of TEST pixels. IoU divides overlap by the union for one class. We sum pixel counts over the entire split first, then give the three IoUs equal weight. A high pixel accuracy can hide difficulty at the border. The spaniel example shows a missed band around the feet.
- **How does the comparison work?** The semantic pet IoU is 66,428,590 / 78,111,938 = 85.04%. The unweighted mean of individual pet IoUs is 83.44%. Use the first figure for Table 2.2 and for the primary paired score. The second gives equal importance to every image.

## Reproduce in PowerShell

Run in this worktree. PET_RAW_ROOT was initially unset. The local raw folder has an images junction to the original checkout and a separate copy of the extracted Oxford annotations. Keep the original checkout in place. The archive in the parent directory matches the team's recorded SHA-256, 52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91. On another computer, point PET_RAW_ROOT at the extracted [Oxford dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) containing images, annotations/trimaps and the two official lists. No split regeneration is needed.

~~~powershell
Set-Location 'C:\Users\user\Documents\CV-Member2\semantic'
$env:PET_RAW_ROOT = (Resolve-Path '..\raw').Path
python -m unittest discover -s tests -p 'test_semantic*.py' -v
python -m src.semantic.report
python -m src.semantic.paired
~~~

The figure builder needs Member 2's local .cache/semantic arrays and prediction folders. The paired audit reads the tracked predictions directly and only needs the Oxford data. The CSV, logs and PDF can be read without these. To train an independent reproduction, use a new output directory in a fresh shell. The cache is shared, so use the same verified dataset.

~~~powershell
Set-Location 'C:\Users\user\Documents\CV-Member2\semantic'
$env:PET_RAW_ROOT = (Resolve-Path '..\raw').Path
$env:PET_SEG_OUT = '.cache/reproduction-' + (Get-Date -Format yyyyMMdd-HHmmss)
python -m src.semantic.data
python -m src.semantic.train --smoke
python -m src.semantic.train
python -m src.semantic.evaluate
python -m src.semantic.report
python -m src.semantic.paired
~~~

Use Python 3.11+ with NumPy, Pillow, PyTorch and torchvision. The measured run used Python 3.14.8, NumPy 2.5.2, Pillow 12.3.0, torch 2.14.1+cu126, torchvision 0.29.1+cu126, CUDA 12.6 and cuDNN 91002. The first run needs the torchvision ResNet-18 ImageNet weights in the Torch cache or network access. Seed 42 controls initialization, shuffling and flips. CUDA algorithms and timing may vary. Only run evaluate on a fresh, fully selected experiment. Use the saved run for the report.

## Evidence and timing

- The base was origin/main at 34de67c. The code uses src.data_loader.load_rgb and the fixed manifest order. Data checks cover official membership, disjointness, file pairing, shape, mask IDs and SHA-256 hashes. Raw indices 1 / 2 / 3 correspond to pet / background / unclassified border. The model and saved three-class PNGs use 0 / 1 / 2. TRAIN contained 2,944 photos. The overlays show photo, composite and target.
- The smoke run used 32 TRAIN and 16 VAL images. Losses were 1.1414 and 1.1258. Reloading smoke.pt reproduced every prediction. smoke_prediction.png shows Abyssinian_105, target and two-step prediction. It was excluded from selection.
- Each run used AdamW, weight decay 0.01, fixed learning rate, unweighted cross-entropy, batch 16, ImageNet RGB normalization and a 50% chance of horizontal flipping on TRAIN. Training and inference used bfloat16 autocast on an RTX 4050 Laptop GPU (6 GB), Windows 11, Intel Core i7-13700H, 16 GB RAM. The loss uses float32 logits.
- Timing uses a synchronized wall clock. TRAIN includes shuffle, paired augmentation, normalization, forward pass, loss, backward pass, optimizer and metric collection. It excludes preparing and transferring the dataset, model construction, validation, logging and checkpoint writes. The selected three epochs took 54.31 s. The two complete runs took 87.07 and 115.43 s of training plus 23.38 s total VAL loop time. A Windows file lock interrupted the log rename after the first complete run. Its intact fifth row was recovered and the saved best checkpoint reproduced the exact VAL confusion matrix before run two. The recovery check and pause are outside these timings.
- Inference sums synchronized batch times for normalization, forward pass and argmax, starting from device-resident bytes. Excludes disk I/O, initial transfers, loss, metrics and PNG writes. VAL averaged 1.34 ms per image and TEST 1.62 ms per image. These are batched averages. TEST loop time including metrics was 10.02 s.
- Under results/semantic, experiment.json records the configuration. history.json and curves.csv hold per-epoch evidence. Confusion rows are ground truth. selected.json stores the winning row, timestamp and hash of best.pt (50,137,435 bytes, state dict only). before_test.json records the protocol and selection hashes. test.json stores the single model evaluation. semantic_pet_per_image.csv and semantic_pet_summary.json were recomputed from PNGs and original targets. The audit matched the full three-class confusion matrix. Weights, dense PNGs and ZIPs remain local.

## Member 3 exchange

Start from the [Member 3 prompt](MEMBER3_PROMPT.md) on branch `milestone2/member2-semantic`. All semantic predictions are tracked in [test_predictions.npz](../results/semantic/test_predictions.npz). Run `python -m src.semantic.bundle` from the repository root with PET_SEG_OUT unset to verify the checksum, selected model and ID order. This needs NumPy and Pillow only. No external handoff, model download, local PNG folders or preprocessing cache is required. The comparison still needs the original Oxford trimaps and photos under PET_RAW_ROOT or data/raw.

The file stores image_ids and uint8 labels shaped [3669,256,256] in manifest order. The binary semantic pet mask for row i is `labels[i] == 0`. The original ResNet-18 TEST predictions belong to Table 2.2. The [later validation results](MEMBER2_EFG.md) do not replace these masks.

Member 2 chose option 1 before TEST. Member 3 should confirm it and report their own training border rule. Use the ignored folder `.cache/member3` for local detector outputs.

1. Provide a directory with settings.json copied from member3_settings_template.json. Leave the nested protocol unchanged as a record of the pre-TEST rule. Fill in the checkpoint SHA-256, training target border convention, NMS IoU, detector score floor (at most 0.50), maximum detections, and image and mask coordinate transforms. Set confirmed to true only after agreement.
2. Provide one <image_id>.npz per official TEST ID. Include post-NMS pet detection probabilities in masks of shape [N,H,W] at original photo size, scores [N] in [0,1], labels [N] with pet = 1, and boxes [N,4] in original pixel coordinates x1,y1,x2,y2. Remove padding and undo crops or resizing first. Store zero-length arrays with these same dimensions for no detections. No object arrays. Example for torchvision output already restored to original dimensions follows.

~~~python
np.savez_compressed(folder / f"{image_id}.npz",
    masks=output["masks"][:, 0].detach().cpu().numpy(),
    scores=output["scores"].detach().cpu().numpy(),
    labels=output["labels"].detach().cpu().numpy(),
    boxes=output["boxes"].detach().cpu().numpy())
~~~

3. Run the command below from the repository root with PET_RAW_ROOT set and PET_SEG_OUT unset. All 3,669 files must be present. The evaluator keeps pet detections with score ≥ 0.50, thresholds probabilities at ≥ 0.50, takes the union, uses an empty mask if none qualify, and resizes with nearest neighbour to the common 256×256 grid. Ground truth is Oxford index 1 only. Border is negative for both models. Empty unions have undefined individual IoU and are excluded from the image mean.

~~~powershell
python -m src.semantic.paired --member3 .cache/member3 --output results/instance/paired
~~~

The command writes paired_per_image.csv, paired_iou.csv, paired_summary.json and paired_examples.png. It uses the same ground truth for both predictions, in fixed manifest order. TEST positions 0, 800, 1850 and 2850 were set before evaluation. Until these files are available, the joint comparison is pending.
