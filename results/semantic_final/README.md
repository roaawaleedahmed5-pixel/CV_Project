Final frozen model: U-Net ResNet-50 trial F, epoch 12.

TEST mean IoU 83.01%, pet IoU 89.74%, background IoU 94.73%, border IoU 64.55%, pixel accuracy 94.19%.

Paired comparison uses Member 3 saved per-image counts from b242ff4. U-Net advantage is 1.39 percentage points pooled pet IoU, with descriptive paired 95% interval +1.12 to +1.66. Original ResNet-18 evidence remains under results/semantic.

Run python -m src.semantic.final_report to rebuild tables and plots from saved evidence. The final_test module is guarded against repeat evaluation. See report/Member2_Milestone2_Final_ResNet50_Report.docx and report/Member2_Member3_Final_Segmentation_Comparison.docx for methods, chronology and timing caveats.
