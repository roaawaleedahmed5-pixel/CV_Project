# Member 2 · Follow-up validation study

**Final-model update.** Trial F has now completed TEST evaluation with 83.01% mean IoU and 89.74% pet IoU. See [the current final results and updated Member 3 comparison](MEMBER2_FINAL.md). The study record below preserves its original experiment chronology and scores.

[Report supplement](../report/Member2_Validation_Supplement.pdf) · [Best checkpoints](../results/semantic_round2/validation.csv) · [Every epoch](../results/semantic_round2/epochs.csv) · [Architecture](../results/semantic_round2/architecture.png) · [Masks](../results/semantic_round2/val_examples.png)

The study followed the original TEST evaluation. Only TRAIN and VAL were used for the new runs. The original [Table 2.2](../results/semantic/table_2_2.csv), TEST predictions and Member 3 exchange continue to refer to the first ResNet-18 model. Trial D has no TEST result. Keep these results separate in the final report.

| Run | Encoder | Initial LR | Loss | Extra augmentation | Best epoch | VAL mean IoU | VAL border IoU |
|---|---|---:|---|---|---:|---:|---:|
| Original | ResNet-18 | 0.0003 | CE | No | 3 | 77.35% | 53.88% |
| A | ResNet-18 | 0.0001 | CE | No | 12 | 79.86% | 57.38% |
| B | ResNet-18 | 0.0003 | Weighted CE | No | 12 | 80.34% | 58.76% |
| C | ResNet-18 | 0.0003 | Weighted CE | Yes | 12 | 80.47% | 59.15% |
| D | ResNet-34 | 0.0001 | Weighted CE | Yes | 10 | **81.21%** | **60.09%** |

Trial D improved all three classes relative to the original VAL checkpoint. Its pet, background and border IoUs rose by 3.55, 1.83 and 6.21 percentage points. The model achieved 93.57% pixel accuracy. In the first example the new prediction recovers the cat's tail. In the second it still mislabels some of the region below the cat. The four examples were fixed by VAL index before comparing predictions.

**For the oral assessment.** I made errors on rare border pixels more expensive, trained with a decreasing learning rate and tested a deeper encoder. The best combination improved mean IoU by 3.86 percentage points on validation. Only B versus C isolates the extra augmentation, which gained 0.13 points in this single-seed comparison. Because C and D differ in both encoder and learning rate, we cannot attribute their difference to depth alone.

## Protocol and cost

- The fixed 2,944 TRAIN and 736 VAL image IDs, 256 × 256 RGB inputs and class mapping match the [original procedure](MEMBER2_SEMANTIC.md). Every new model fine-tuned all ImageNet-1K V1 encoder layers and trained a fresh decoder and head. D uses ResNet-34 stages with 3, 4, 6 and 3 basic blocks. The skip shapes and outputs match the earlier ResNet-18 network.
- Each run used seed 42, AdamW with weight decay 0.01, batch 16 and bfloat16 autocast. A cosine schedule with a 12-epoch period decayed toward 5% of the starting rate. We kept the first highest pooled VAL mean IoU checkpoint. None of the four runs triggered the three-epoch early stopping rule. The final epoch of D scored 81.18%, slightly below epoch 10.
- Weights are (largest TRAIN class pixel count / class pixel count) raised to 0.25. This modest boost gives pet, background and border weights of 1.185, 1.000 and 1.508. Validation cross-entropy is always unweighted. Compare runs by VAL IoU. The training losses have different weights.
- Every run uses paired 50% horizontal flips. C and D also crop a random square 60% of the time with side length 82–100% of the original. One sampling grid applies bilinear interpolation to RGB and nearest neighbour to the mask. Gain and contrast factors in [0.85,1.15] apply to RGB with probability 70%.
- Total training took 915.56 s and validation took 97.69 s across 48 epochs on the RTX 4050 Laptop GPU. These sums exclude checkpoint verification, warm-ups, benchmarking, loading and saving. Training through the winning epoch took 191.52 s. See epochs.csv for cumulative training time per run and raw validation inference times in seconds.
- After selection we audited both models and measured normalization, forward pass and argmax on device-resident images, synchronized before and after each batch. One full VAL warm-up preceded three measured passes per model. Median time was 1.08 ms/image for the original and 1.42 for D, an increase of about 31%. D has 22,619,875 trainable parameters, versus 12,511,715. Inference excludes loading, transfers, loss, metric computation and disk writes.
- All four best checkpoints reproduced their saved VAL confusion matrices. The archive contains the chosen D.pt, all run logs and the comparison. All four state dictionaries are local in results/semantic_round2. The 90,625,483-byte D.pt contains model weights only. The hash and selection are in candidate.json. Restore with `src.semantic.train.restore(path, depth=34)`.

## Reproduce in the existing worktree

The original data cache, data_checks.json, selected.json, experiment.json and best.pt are required. A new experiment uses its own destination. The original run remains in results/semantic. Use the same software environment as the first study and allow torchvision to download the ResNet-34 weights if needed.

~~~powershell
Set-Location 'C:\Users\user\Documents\CV-Member2\semantic'
python -m unittest discover -s tests -p 'test_semantic*.py' -v
$env:PET_SEG_ROUND2 = '.cache/val-' + (Get-Date -Format yyyyMMdd-HHmmss)
python -m src.semantic.round2
python -m src.semantic.val_report
~~~

The second command after setting the directory generates CSVs, curves, example masks, the diagram and repeated timings from the four saved checkpoints. Use a fresh directory to preserve the recorded measurements. Device timings and CUDA results can vary.
