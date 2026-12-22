# Member 2 final ResNet-50 U-Net

Trial F, selected at epoch 12 by 82.25% VAL mean IoU, is the final improved semantic model. Its frozen checkpoint reproduced its saved VAL confusion matrix before one TEST pass across all 3,669 official IDs. The original ResNet-18 TEST evaluation preceded the later TRAIN/VAL studies. This evaluation follows those studies.

| Metric | VAL | TEST |
| --- | ---: | ---: |
| Mean IoU | 82.25% | 83.01% |
| Pet IoU | 89.99% | 89.74% |
| Background IoU | 94.64% | 94.73% |
| Border IoU | 62.12% | 64.55% |
| Pixel accuracy | 94.04% | 94.19% |

## Updated Member 3 comparison

ResNet-50 U-Net pooled TEST pet IoU is 89.74%. Mask R-CNN is 88.36%. The U-Net advantage is 1.39 percentage points, with a descriptive paired bootstrap interval from +1.12 to +1.66 points across 2,000 image resamples with seed 42. U-Net scores higher on 2,054 images, Mask R-CNN on 1,606, with 9 ties.

The comparison reuses Member 3 frozen per-image intersection and union counts from b242ff48ed273650c0cb932f1dce4dee96710afc. Those counts reproduce the original published scores. The original detector masks are unavailable locally, so the revised numerical comparison uses the audited counts. The source files and checkpoint identity are retained under results/semantic_final/member3_evidence/.

The original ResNet-18 score of 85.04% remains a historical baseline. Its old paired figures and statistics describe that model. The final model uses the new prediction archive and comparison tables.

## Outputs and reproduction

- [Full final Member 2 report](../report/Member2_Milestone2_Final_ResNet50_Report.docx)
- [Standalone Member 2 and Member 3 comparison](../report/Member2_Member3_Final_Segmentation_Comparison.docx)
- [Complete explanation PDF](../report/Member2_Milestone2_Complete_Final_Explanation.pdf)
- [Final Table 2.2](../results/semantic_final/table_2_2_final.csv)
- [Paired comparison table](../results/semantic_final/paired_iou.csv)
- [Comparison statistics](../results/semantic_final/paired_summary.json)
- [Comparison figure](../results/semantic_final/paired_comparison.png)
- [Final predictions](../results/semantic_final/predictions.png)
- [Saved-label audit](../results/semantic_final/saved_prediction_audit.json)

Run `python -m src.semantic.final_report` from the repository root to rebuild reporting from saved labels and counts. The guarded `python -m src.semantic.final_test` evaluator refuses a repeat after its pre-TEST record exists. The frozen F weights remain local at results/semantic_round3/F.pt.

The 17 semantic checks passed. The final predictions independently reproduce the TEST confusion counts. TEST inference is 9.31 s total and 2.54 ms/image in batches on RTX 4050, including normalization, forward pass and argmax. Member 3 used RTX 3050 for TEST with different batching, precision and timer boundaries, so the recorded times are not a controlled speed comparison.

Figure regeneration also requires the verified `.cache/semantic/test.npy` prepared by the existing semantic data pipeline. Reading the published reports, figures and CSVs requires no cache. Raw Oxford data and the large F checkpoint remain local, following the existing project convention.
