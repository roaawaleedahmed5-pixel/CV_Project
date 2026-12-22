"""Build the scoped Milestone 2 ConvNeXt and classifier evaluation report."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from build_milestone2 import (
    DEEP, ROOT, TUNE, architecture, chart, confusion_panel, csv_rows, page_footer,
    pct, read_json, styles, table,
)


OUT = ROOT / "report/CSE480_Milestone_2_ConvNeXt_and_Evaluation.pdf"
INITIAL = DEEP / "convnext_tiny/run_20261219_174025"


def main():
    comparison = csv_rows(DEEP / "table_2_1_classifiers.csv")
    initial = read_json(INITIAL / "official_test/summary.json")
    tuned = read_json(TUNE / "official_test/summary.json")
    grid = csv_rows(INITIAL / "initial_search/search_results.csv")
    trials = csv_rows(TUNE / "winner_search/search_results.csv")
    assert len(grid) == 8 and len(trials) == 12
    assert initial["samples"] == tuned["samples"] == 3669
    story = []

    def p(text, style="M2Body"):
        story.append(Paragraph(text, styles[style]))

    def page(title):
        story.append(PageBreak())
        p(title, "M2Heading")

    def caption(text):
        story.append(Spacer(1, 5))
        p(text, "M2Small")

    p("CSE480 · MILESTONE 2", "M2Sub")
    p("ConvNeXt-Tiny and<br/>classifier evaluation", "M2Title")
    p("Oxford-IIIT Pet breed classification", "M2Sub")
    p("ConvNeXt-Tiny was implemented for 37-breed recognition and evaluated under the shared classifier protocol. The initial validation comparison selected ConvNeXt-Tiny for a separate five-hyperparameter random search. The frozen initial and tuned checkpoints were evaluated on the official TEST split.")
    story.append(table(("Selected checkpoint", "VAL accuracy", "TEST accuracy", "TEST macro-F1", "Correct"),
                       [[name, pct(s["val_accuracy"]), pct(s["accuracy"]), pct(s["macro_f1"]),
                         f"{s['correct']:,}/3,669"]
                        for name, s in (("Initial · Trial 02", initial), ("Tuned · Trial 04", tuned))],
                       [165, 80, 80, 80, 85]))
    caption("The best validation accuracy determined checkpoint selection. Tuning improved the initial TEST result by eight correct predictions, or 0.22 percentage points.")
    p("Scope", "M2Sub")
    p("The report documents model implementation, the GPU training handoff, validation selection, official classifier evaluation and reproducibility. The comparison table includes ResNet-50, Swin-Tiny and the Milestone 1 frozen-feature baseline on the same TEST images.")

    page("Model and experimental protocol")
    story.extend(architecture("ConvNeXt-Tiny · 27,848,581 parameters", [
        ("RGB input", "3 × 224 × 224"), ("Stem + four stages", "96 → 768 channels"),
        ("Average pool + norm", "768 features"), ("New linear head", "37 breed logits"),
    ], "ImageNet weights initialized the backbone and classifier normalization. The original 1,000-class projection was replaced with a 37-class projection."))
    p("Full fine-tuning updated the complete network. Last-stage fine-tuning updated the final downsampling layer, last stage and classifier head. Head-only mode was implemented for reuse. Frozen stages were kept in evaluation mode during training.")
    story.append(table(("Split", "Images", "Purpose"), [
        ("TRAIN", "2,944", "Fit weights with random crop, flip, rotation, and brightness and contrast jitter."),
        ("VAL", "736", "Select the best epoch, initial classifier and tuned configuration."),
        ("TEST", "3,669", "Measure the performance of the frozen checkpoints."),
    ], [80, 65, 345]))
    caption("The fixed Oxford-IIIT Pet manifests supplied image IDs and breed labels. The same split was reused across classifiers.")
    p("The shared trainer used ImageNet normalization, cross-entropy, AdamW, cosine learning-rate annealing, a maximum of 12 epochs, batch size 32, seed 42 and early-stopping patience of seven epochs. Validation and testing used deterministic 224 × 224 resize and normalization.")
    p("GPU execution and checkpoint verification", "M2Sub")
    p("The supplied one-command runner checked the dataset and CUDA, performed a smoke run, and verified that its checkpoint reloaded. Initial and tuning runs were executed on an RTX 4060 Laptop GPU with CUDA mixed precision. The returned validation records and selected checkpoints were independently checked on CPU.")

    page("Initial classifier trials")
    story.append(table(("Trial", "Learning rate", "Weight decay", "Fine-tuning", "Best epoch", "VAL", "Run time"), [
        [r["trial_id"], r["lr"], r["weight_decay"], r["freeze_mode"].replace("_"," "),
         r["best_epoch"], pct(r["best_val_accuracy"]), f"{float(r['training_duration_seconds'])/60:.2f} min"]
        for r in grid
    ], [70, 72, 73, 79, 59, 61, 76]))
    caption("The eight initial trials used the common grid. Trials 02 and 04 tied on VAL. The earlier-trial rule selected Trial 02 at epoch 10. Its score of 712/736 placed ConvNeXt-Tiny first among the three architectures on VAL.")
    for label, path in (
        ("Initial Trial 02", INITIAL / "initial_search/trial_02/history.csv"),
        ("Tuned Trial 04", TUNE / "winner_search/trial_04/history.csv"),
    ):
        history = csv_rows(path)
        series = [(name, [(int(r["epoch"]), 100 * float(r[field])) for r in history])
                  for name, field in (("TRAIN", "train_accuracy"), ("VAL", "val_accuracy"))]
        low = min(y for _, points in series for _, y in points)
        story.append(chart(label, series, [(e, str(e)) for e in (1, 4, 7, 10, 12)],
                           (int(low // 10) * 10, 100), "Epoch", "Accuracy (%)", height=144))
        story.append(Spacer(1, 6))
    caption("Training and validation curves for the two reported checkpoints. Each was selected at the first epoch achieving its highest validation accuracy.")

    page("Winner-only ConvNeXt tuning")
    settings = (("lr", "LR"), ("weight_decay", "Weight decay"), ("dropout", "Dropout"),
                ("label_smoothing", "Smoothing"), ("augmentation_strength", "Augment"))
    story.append(table(("Table 2.4", *[label for _, label in settings], "Best epoch", "VAL"), [
        [r["trial_id"], *[r[field] for field, _ in settings], r["best_epoch"], pct(r["best_val_accuracy"])]
        for r in trials
    ], [66, 62, 68, 53, 62, 56, 54, 69]))
    caption("Twelve unique combinations were drawn with seed 42, within the course limit of 30. Every trial started from ImageNet weights. Full fine-tuning, batch size 32, and the common TRAIN and VAL splits were fixed.")
    p("Trials 04 and 06 tied at 713/736 VAL accuracy. Trial 04 was selected at epoch 10 by the earlier-trial rule. Its configuration used learning rate 0.0001, weight decay 0.003, zero dropout, 0.1 label smoothing and 1.0 augmentation strength.")
    story.append(table(("Selected trial", "Official TEST accuracy", "Official TEST macro-F1", "Correct"),
                       [["Trial 04", pct(tuned["accuracy"]), pct(tuned["macro_f1"]), f"{tuned['correct']:,}/3,669"]],
                       [140, 120, 130, 100]))
    caption("The selected tuning checkpoint received one official TEST evaluation. All other tuning trials were assessed on validation.")

    page("Validation by tuning setting")
    for field, label in (("lr", "Learning rate"), ("weight_decay", "Weight decay"), ("dropout", "Dropout"),
                         ("label_smoothing", "Label smoothing"), ("augmentation_strength", "Augmentation strength")):
        values = sorted({float(r[field]) for r in trials})
        points = [(values.index(float(r[field])), 100 * float(r["best_val_accuracy"])) for r in trials]
        story.append(chart(label, [("", points)], [(i, f"{v:g}") for i, v in enumerate(values)],
                           (95.4, 97.2), label, "Best VAL accuracy (%)", height=116, scatter=True))
        story.append(Spacer(1, 3))
    caption("Each point represents one trial. The settings varied jointly, so these plots describe associations across the random search. Overlaid points share the same score and setting.")

    page("Official classifier evaluation")
    p("Checkpoint metadata and TEST manifest membership were verified before inference. The evaluator saved per-image predictions and confusion counts. Accuracy was recomputed from the confusion-matrix diagonal. Macro-F1 was recomputed as the equal-weight mean of the 37 per-breed F1 values.")
    story.append(table(("Table 2.1", "VAL", "TEST", "Macro-F1", "Parameters", "Size", "Train", "CPU forward"), [
        [r["classifier"], pct(r["val_accuracy"]), pct(r["test_accuracy"]), pct(r["test_macro_f1"]),
         f"{int(r['parameters']):,}", f"{int(r['size_bytes'])/2**20:.2f} MiB",
         f"{float(r['training_seconds'])/60:.2f} min" if float(r["training_seconds"]) else "Frozen",
         f"{float(r['inference_ms_per_image']):.2f} ms" if r["inference_ms_per_image"] else "Legacy"]
        for r in comparison
    ], [114, 42, 43, 52, 67, 55, 57, 60]))
    caption("Initial ConvNeXt-Tiny led Swin-Tiny by one correct TEST prediction. The separately tuned checkpoint belongs to Table 2.4. Figure colors show the prediction share within each actual breed.")
    story.append(confusion_panel(comparison))
    caption("Official TEST confusion matrices. Rows represent annotated breeds and columns represent predicted breeds. The baseline uses the saved Milestone 1 confusion counts.")
    p("Deep-model forward timing used the same Ryzen 7 7730U, batch 16, four CPU threads and float32. It excludes image loading, preprocessing and scoring. Training times describe the selected trial on its original device. Baseline extraction and cached voting were timed separately. Deep sizes are complete checkpoint file sizes.")

    page("Implementation, verification and evidence")
    p("Implementation and handoff", "M2Sub")
    p("The ConvNeXt model, shared-trainer integration, GPU launcher and five-setting search were implemented. GPU training was executed by the CNN workstream. The returned result archives were checked against the fixed trial plans and the chosen checkpoints were independently reloaded.")
    p("Evaluation and integration", "M2Sub")
    p("The four frozen checkpoints evaluated on the official TEST split were ResNet-50, Swin-Tiny, initial ConvNeXt-Tiny and tuned ConvNeXt-Tiny. Predictions, confusion counts, macro-F1, accuracy and CPU timings were exported. Table 2.1 and Table 2.4 were assembled from those saved records.")
    story.append(table(("Evidence", "Repository location"), [
        ("ConvNeXt model and runner", "src/deep_classification/models/convnext_tiny.py and scripts/run_member5_gpu.py"),
        ("Trial plan and histories", "results/deep_classification/convnext_tiny/"),
        ("Official evaluation script", "scripts/evaluate_member5_test.py"),
        ("Results tables", "results/deep_classification/table_2_1_classifiers.csv and table_2_4_convnext_tuning.csv"),
        ("Reproduction notebook", "notebooks/09_milestone2_table_2_1_demo.ipynb"),
        ("Offline evidence viewer", "milestone_gui/milestone2.html"),
    ], [146, 344]))
    caption("The demonstration notebook recomputes classification metrics from saved confusion counts. It was run successfully in a fresh local Jupyter session.")
    p("Limitations", "M2Sub")
    p("The experiment used one split and one seed. Small accuracy differences do not establish a stable ranking on new samples. The tuning plot varies settings jointly. Cross-device training durations and separately recorded Milestone 1 costs require distinct timing interpretations.")

    pdf = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=49, rightMargin=49,
                            topMargin=46, bottomMargin=56,
                            title="CSE480 Milestone 2 ConvNeXt-Tiny and Classifier Evaluation")
    pdf.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    print(OUT)


if __name__ == "__main__":
    main()
