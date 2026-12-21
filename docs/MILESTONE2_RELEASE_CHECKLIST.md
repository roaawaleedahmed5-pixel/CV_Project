# Milestone 2 release checklist

The classifier and primary semantic evidence are integrated. The team release is waiting for the Mask R-CNN experiment and the paired TEST comparison.

| Course requirement | Evidence | Status |
|---|---|---|
| Fixed Oxford-IIIT Pet split | `data/manifests/` and evaluator membership checks | Verified for the classifier and semantic runs |
| Three classifiers and Milestone 1 reference | [Table 2.1](../results/deep_classification/table_2_1_classifiers.csv), [comparison notes](MILESTONE2_CLASSIFIER_COMPARISON.md) and official TEST predictions | Complete |
| Selected classifier tuning | [Table 2.4](../results/deep_classification/table_2_4_convnext_tuning.csv), search plan, all 12 VAL trials and selected Trial 04 TEST | Complete |
| Semantic segmentation | [Table 2.2](../results/semantic/table_2_2.csv), curves, metrics and semantic TEST masks | Complete for the selected U-Net ResNet-18 run |
| Instance segmentation | [Member 3 run guide](INSTANCE_TRAINING_RUN.md), implementation and smoke artifacts | Waiting for both official VAL histories, frozen selection and official TEST box and mask AP |
| Paired pet-mask IoU and examples | Semantic mask bundle and paired evaluator | Waiting for the selected Mask R-CNN export with all 3,669 TEST IDs |
| Milestone report and figures | [Integrated PDF](../report/CSE480_Milestone_2_Report.pdf) covers available results, diagrams, training and tuning plots, predictions, cost plots and individual contributions | Add Table 2.3, official Mask R-CNN curves and prediction examples, cost evidence and paired figures before release |
| Demonstration notebook | [Table 2.1 reproduction](../notebooks/09_milestone2_table_2_1_demo.ipynb) | Executed successfully in a fresh local Jupyter kernel. Teammate review is pending |
| Offline walkthrough | [Milestone 2 GUI](../milestone_gui/milestone2.html) | Classifiers and semantic results verified. Instance evidence pending |
| Git tag | `m1-final` exists | Create `m2-final` on the verified integrated commit after the remaining evidence is reviewed |

## Remaining team handoff

- **Member 3** provides the two Mask R-CNN validation histories and the frozen VAL choice, with checkpoint provenance. The selected detector is scored on TEST once under the documented protocol. Include Table 2.3, the TEST summary, timing details, validation curves and prediction examples. The detector protocol records its treatment of empty trimaps.
- **Members 2 and 3** verify the paired mask comparison using both models' predictions on the fixed TEST IDs and the agreed pet target. Provide paired IoU and representative images for the report.
- **Member 5** integrates the instance and paired evidence, updates the report and GUI, and checks the release commit with the team.
- **All members** review the contribution statements and prepare to explain or modify the shared code for the oral assessment.

## Verification in this checkout

The targeted checks passed: 16 classifier tests and 19 instance and paired-semantic tests. The notebook recomputes accuracy and macro-F1 from the saved confusion counts. No classifier or segmentation training is part of these verification checks. No new official TEST inference was run while building this package. The reports and notebook can be shared without copying the Git-ignored model weights.
