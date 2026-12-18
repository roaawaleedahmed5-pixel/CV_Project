# Member 3 · Milestone 2 instance segmentation

I am Member 3 on the Oxford-IIIT Pet project. Implement, run and verify my Mask R-CNN work for Table 2.3 and the paired comparison with Member 2. Use the repository directly. The semantic predictions, protocol, ID lists and evaluation code are on the Member 2 branch. No separately shared files or U-Net checkpoint are needed.

## 1. Start from the right branch

Repository: https://github.com/roaawaleedahmed5-pixel/CV_Project

Inspect the current repository, branch, local edits and worktrees first. Preserve all existing work. Fetch origin and use `origin/milestone2/member2-semantic` as the base for my **own local** branch `milestone2/member3-maskrcnn`. Prefer a separate worktree. If I already have an instance segmentation branch, inspect it and integrate the handoff without losing work. Do not push or merge to main without my approval.

For a new checkout, these commands illustrate the intended setup.

~~~sh
git clone --single-branch --branch milestone2/member2-semantic https://github.com/roaawaleedahmed5-pixel/CV_Project.git CV-Member3
cd CV-Member3
git switch -c milestone2/member3-maskrcnn
~~~

Read `docs/MEMBER2_SEMANTIC.md`, `results/semantic/before_test.json`, `results/semantic/member3_settings_template.json`, `src/semantic/paired.py` and the shared dataset code. From the repository root run:

~~~sh
python -m src.semantic.bundle
python -m unittest discover -s tests -p "test_semantic_pair.py" -v
~~~

The first command verifies the 3,669 predictions and their official ID order in `results/semantic/test_predictions.npz`. Do not rebuild them. Keep TEST data and predictions out of training, validation, error analysis and tuning decisions. Leave PET_SEG_OUT unset. Use the team plan and course brief if available.

## 2. Check data and instance targets

Locate the original Oxford photos and annotations via PET_RAW_ROOT or data/raw. If absent, obtain the official Oxford dataset. Reuse the existing CSVs in data/manifests, saved row order, and src.data_loader.load_rgb. Check counts of 2,944 TRAIN, 736 VAL and 3,669 TEST, disjoint IDs, paired paths and original dimensions. Do not regenerate splits.

Build one foreground instance from all Oxford trimap pixels equal to 1. Treat background 2 and border 3 as non-pet. Document any exceptional targets. The semantic loader maps raw indices 1/2/3 to 0/1/2, so check the representation before thresholding. Prefer the original resolution for instance targets. Use a binary uint8 mask, class 1 for pet, class 0 for background, tight float32 xyxy boxes with exclusive maxima, stable numeric image IDs mapped to manifest IDs, area and iscrowd. Handle empty masks safely. Apply geometric augmentation jointly to images, masks and boxes, using nearest neighbour for hard masks. Save TRAIN target overlays and test box bounds, mask encoding and alignment.

## 3. Train and choose on VAL

Use PyTorch and a torchvision COCO-pretrained Mask R-CNN ResNet-50 FPN. Replace the box and mask predictors for two classes. Write the training and evaluation loops. Record pretrained, frozen and fine-tuned layers. Log the five built-in losses for classification, box regression, mask, RPN objectness and RPN box regression.

Check available hardware, run a small TRAIN/VAL smoke test, verify finite losses, prediction shapes, empty detections, checkpoint save/reload and a working COCO-style AP evaluator. Save a photo beside ground truth and predicted masks, boxes and confidence scores.

Choose a practical budget. Compare at least two learning rates and multiple epoch counts where feasible. Record all epochs, augmentations, optimizer, schedule, stopping rule, seed, batch, resolution, hardware, library versions, model size and timing boundaries. Use TRAIN only to fit. Select the checkpoint by highest **VAL mask AP averaged over IoUs 0.50 to 0.95 in 0.05 steps**, breaking ties by earliest logged checkpoint. Freeze configuration, protocol and checkpoint hash before a single official TEST evaluation.

For VAL and TEST report box AP50, box AP50:95, mask AP50 and mask AP50:95 using a standard evaluator such as pycocotools or torchmetrics. Use original image coordinates. Preserve confidence-ranked detections for AP. The 0.50 confidence cutoff below applies only to the paired pet IoU. Do not use TEST to choose settings.

## 4. Compare the same TEST images

Confirm Member 2's proposed settings before TEST. If they conflict with a team decision, flag it before scoring. Use pet only, count border as non-pet, keep label 1 detections with score ≥ 0.50, threshold mask probabilities at ≥ 0.50, union multiple detections, and use an empty mask when none qualify. Resize that binary union to 256 × 256 with nearest neighbour. Pool intersections and unions across all TEST images. Use the repository evaluator unchanged.

Keep the large detector outputs local in `.cache/member3/`. Copy `results/semantic/member3_settings_template.json` there as `settings.json`. Preserve the entire nested protocol and TEST ID hash. Fill the checkpoint SHA-256, training border rule, NMS IoU, detector score floor (≤ 0.50), maximum detections and image/mask transforms. Set confirmed to true only after agreement. Preserve a copy of the completed settings with the report evidence.

Export one `<image_id>.npz` for every official TEST ID, including no-detection images. Save post-NMS outputs restored to original full-photo height H and width W. Include probability masks [N,H,W], boxes [N,4], scores [N] and labels [N]. Do not binarize or collapse detections before export. Use correctly shaped zero-length arrays for N=0. Save outputs incrementally and check disk space.

~~~python
np.savez_compressed(
    folder / f"{image_id}.npz",
    masks=output["masks"][:, 0].detach().cpu().numpy(),
    boxes=output["boxes"].detach().cpu().numpy(),
    scores=output["scores"].detach().cpu().numpy(),
    labels=output["labels"].detach().cpu().numpy(),
)
~~~

After freezing and evaluating the detector, run this from the repository root with PET_RAW_ROOT set to the extracted Oxford data.

~~~sh
python -m src.semantic.paired --member3 .cache/member3 --output results/instance/paired
~~~

Verify `paired_per_image.csv`, `paired_iou.csv`, `paired_summary.json` and `paired_examples.png`. Member 2's original ResNet-18 U-Net should reproduce **85.04% pooled TEST pet IoU** (66,428,590 / 78,111,938). The later 82.25% is a three-class VAL mean IoU from another checkpoint and cannot be used here. Explain the difference between semantic pet IoU, paired mask IoU and instance AP.

## 5. Deliver my contribution

Save the scripts and focused tests, editable `results/instance/table_2_3.csv` with every VAL setting and the frozen TEST row, chosen configuration, local checkpoint, training losses, VAL AP curves, accuracy versus cost, architecture diagram, parameter counts, inference time and examples of successes and mistakes. Include a short report-ready interpretation, a contribution paragraph and a simple oral assessment guide. Explain FPN, RPN, RoIAlign, the five losses, transfer learning, AP thresholds and the paired comparison.

Give me actual measured results, commands to reproduce them, paths, checks passed and a precise list of anything pending. Complete all feasible work. Never invent scores or report smoke results as final. Keep the original Member 2 evidence unchanged.
