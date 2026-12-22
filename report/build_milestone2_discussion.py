"""Build the personal Milestone 2 discussion guide from the verified team results."""
from reportlab.lib.pagesizes import A4
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from build_milestone2 import DEEP, ROOT, TUNE, architecture, csv_rows, pct, read_json, styles, table


OUT = ROOT / "docs/CSE480_Milestone_2_Discussion_Guide.pdf"


def footer(canvas, doc):
    canvas.setFont("Helvetica", 8)
    canvas.drawString(49, 31, "CSE480 / Personal discussion guide")
    canvas.drawRightString(A4[0] - 49, 31, str(doc.page))


def main():
    rows = csv_rows(DEEP / "table_2_1_classifiers.csv")
    initial = next(row for row in rows if row["classifier"] == "ConvNeXt-Tiny")
    tuned = read_json(TUNE / "official_test/summary.json")
    trials = csv_rows(TUNE / "winner_search/search_results.csv")
    semantic = next(row for row in csv_rows(ROOT / "results/semantic/table_2_2.csv")
                    if row["split"] == "TEST" and row["chosen"] == "True")
    story = []

    def p(text, kind="M2Body"):
        story.append(Paragraph(text, styles[kind]))

    def h(text):
        p(text, "M2Sub")

    def page(title):
        if story:
            story.append(PageBreak())
        p(title, "M2Heading")

    p("CSE480 · PERSONAL DISCUSSION PREPARATION", "M2Sub")
    p("From pet photos<br/>to verified results", "M2Title")
    p("Milestone 2 discussion guide", "M2Heading")
    p("Use this guide to explain the experiment in order, defend the split and checkpoint choices, and find the corresponding code if you are asked to modify it.")
    h("Your opening explanation")
    p("“In Milestone 1 we used pretrained Swin features and cosine 5-NN to classify pet breeds. In Milestone 2 we trained networks to output breed scores directly and built segmentation models for pet masks. I implemented ConvNeXt-Tiny and its training handoff, ran the winner-only tuning process with a teammate’s GPU, then evaluated the frozen classifier checkpoints on our common TEST split. I verified the metrics and assembled the comparison, reproduction notebook and visual walkthrough.”")
    story.append(Spacer(1, 10))
    story.append(table(("Question", "Answer in one line"), [
        ("What was predicted?", "37 pet breeds for classification. Pet, background and border for semantic segmentation."),
        ("How were choices made?", "TRAIN updated weights. VAL selected epochs, settings and the architecture for tuning."),
        ("What was the reference?", "Frozen Swin features plus cosine 5-NN reached 90.57% official TEST accuracy."),
        ("What won on VAL?", f"ConvNeXt-Tiny at {pct(initial['val_accuracy'])} in the initial comparison."),
        ("What was the final tuned score?", f"{pct(tuned['accuracy'])} official TEST accuracy and {pct(tuned['macro_f1'])} macro-F1."),
    ], [158,332]))
    h("Your role and the GPU handoff")
    p("You developed and checked the ConvNeXt model, runner, tuning plan, and evaluation. The teammate who owns ResNet-50 executed the GPU training. You reloaded and verified the returned checkpoints, then ran the official classifier TEST passes on your laptop’s CPU.")

    page("1. The data and the two pipelines")
    h("An image, a label and a trimap")
    p("An image ID identifies a photo. Its breed label is one integer from 0 through 36. The trimap is a separate image with a class for each pixel. Breed labels supervise classification. Trimaps supervise segmentation and define the pet regions used by the detector.")
    story.append(table(("Split", "Count", "What we did with it"), [
        ("TRAIN", "2,944", "Fit classifier weights. Apply random augmentation so the model sees varied versions of the training photos."),
        ("VAL", "736", "Measure performance after each epoch, save the best checkpoint, and choose settings."),
        ("TEST", "3,669", "Evaluate the frozen selection once on the official list."),
    ], [89,72,329]))
    h("Milestone 1: feature vectors and neighbours")
    p("Each photo was converted into numbers by descriptors such as colour, LBP, GLCM, HOG or a frozen Swin backbone. We standardized columns using TRAIN means and standard deviations, then applied those same statistics to VAL and TEST. In cosine 5-NN, the five most similar labelled TRAIN feature vectors vote for the breed.")
    h("Milestone 2: images and a learned classifier")
    p("A 224 × 224 RGB photo becomes a tensor of shape [3, 224, 224]. A batch adds a first dimension, for example [32, 3, 224, 224]. The backbone turns each photo into features. A new head turns those features into 37 scores called logits. The largest logit determines the prediction.")
    p("Example. If the scores for Pug, Beagle and Boxer are 2.4, 0.8 and −0.2 in a simplified three-class illustration, Pug wins. In the project the classifier applies the same decision across 37 scores. The classification head learns from TRAIN label errors.")
    h("Why freeze the split?")
    p("The same manifests let us compare models on identical photos. Inspecting TEST accuracy while changing settings would let TEST influence the choices and weaken its value as an independent final check.")

    page("2. ConvNeXt architecture and a training step")
    story.extend(architecture("ConvNeXt-Tiny forward pass", [
        ("RGB photo", "3 × 224 × 224"), ("Stem and stages", "96 → 768 channels"),
        ("Pool + normalize", "768 features"), ("New linear head", "37 logits"),
    ], "The pretrained feature stages shrink the spatial grid from 56 × 56 to 7 × 7. Global average pooling gives one number per channel."))
    h("What transfer learning changes")
    p("ImageNet weights provide a useful starting point for identifying textures and shapes. We preserved the pretrained backbone and head normalization, then replaced the 1,000-class projection with a 37-class linear head. The new weights start randomly initialized. The final checkpoint has 27,848,581 parameters and occupies about 106.30 MiB on disk.")
    story.append(table(("Freeze mode", "What the optimizer can update"), [
        ("Head only", "Classification head, including the retained classifier normalization."),
        ("Last stage", "Final downsampling layer, last feature stage and head."),
        ("Full", "All backbone and classifier parameters."),
    ], [113,377]))
    p("Trial 02 and tuned Trial 04 used full fine-tuning. A frozen parameter keeps its value. Frozen stages are also held in evaluation mode during training so stochastic layers there behave consistently.")
    h("One batch through the trainer")
    p("1. Read the photos and labels. Apply the TRAIN crop, flip, rotation, brightness and contrast transforms, then ImageNet normalization.<br/>2. Run the network forward to get logits.<br/>3. Cross-entropy measures how far the predictions are from the labelled targets.<br/>4. Backpropagation computes gradients. AdamW updates eligible weights.<br/>5. Repeat over all batches to complete one epoch. Run VAL with weights fixed, and save the best checkpoint.")
    h("Why the GPU was useful")
    p("GPU training includes forward passes, backward passes and optimizer steps. Member 1’s RTX 4060 Laptop GPU used CUDA mixed precision. Official TEST on the Ryzen 7 7730U CPU only required forward passes. This let you evaluate all supplied checkpoints on one device.")

    page("3. Initial comparison and winner tuning")
    h("Stage A: choose the architecture")
    p("The shared initial grid tested 2 learning rates × 2 weight decays × 2 freeze modes. Each architecture had eight trials with batch size 32, seed 42, a 12-epoch maximum and VAL stopping patience 7. Each trial started fresh from pretrained weights. Highest VAL accuracy selected the best epoch and then the model’s best trial. Ties retained the earlier trial.")
    story.append(table(("Architecture", "Selected trial", "Best VAL", "What to say"), [
        ("ResNet-50", "03", "95.52%", "A CNN with residual connections."),
        ("Swin-Tiny", "01", "95.92%", "A transformer using local windows and shifted windows."),
        ("ConvNeXt-Tiny", "02", "96.74%", "A modern convolutional backbone. Won validation with 712/736 correct."),
    ], [106,76,66,242]))
    h("Stage B: tune ConvNeXt only")
    p("The brief permits at most 30 random trials and requires at least five tunable settings. We sampled 12 unique combinations with seed 42. We fixed batch 32 and full fine-tuning. Each trial trained on TRAIN and was scored on VAL. The five settings have different jobs.")
    story.append(table(("Setting", "What it controls", "Selected Trial 04"), [
        ("Learning rate", "How large a weight update can be.", "0.0001"),
        ("Weight decay", "AdamW’s penalty on weight magnitude.", "0.003"),
        ("Dropout", "Fraction of head inputs randomly dropped while training.", "0.0"),
        ("Label smoothing", "Spreads some target probability beyond the true class.", "0.1"),
        ("Augmentation strength", "Scales the severity of TRAIN image transforms.", "1.0"),
    ], [121,274,95]))
    p(f"Trials 04 and 06 tied at 713/736 on VAL. The earlier-trial rule selected Trial 04 at epoch 10. Its VAL accuracy was 96.875%, one photo above the initial ConvNeXt checkpoint. The {len(trials)} tuning trials ran as complete independent trials rather than continuing from the initial winner’s weights.")

    page("4. Official evaluation, metric by metric")
    h("From saved checkpoint to predictions")
    p("The evaluator checked the trial ID, model settings and recorded checkpoint metadata. It checked the TEST ID order, breed labels and disjointness from TRAIN and VAL. Then it restored the state dict, ran with gradients disabled, and took argmax over the 37 logits for each photo. Each result includes the image ID, actual breed and predicted breed.")
    h("Confusion matrix and macro-F1")
    p("A 37 × 37 confusion matrix counts actual breeds on rows and predicted breeds on columns. A diagonal cell is a correct prediction. Example. If the model correctly identifies 8 Pugs, calls 2 other dogs Pugs, and misses 4 actual Pugs, Pug precision is 8/10 and recall is 8/12. Pug F1 is 2 × 8 / (8 + 8 + 2 + 4), or 72.73%. Macro-F1 averages that calculation across all 37 breeds.")
    story.append(table(("Checkpoint", "TEST accuracy", "Macro-F1", "Correct"), [
        [r["classifier"], pct(r["test_accuracy"]), pct(r["test_macro_f1"]), f"{int(r['test_correct']):,}"] for r in rows
    ] + [["Tuned ConvNeXt Trial 04", pct(tuned["accuracy"]), pct(tuned["macro_f1"]), f"{tuned['correct']:,}"]],
    [257,83,78,72]))
    h("How to interpret the result")
    p("Table 2.1 compares the initial checkpoints with the Milestone 1 baseline. Initial ConvNeXt led Swin-Tiny on TEST by one photo. Table 2.4 reports the extra-tuned checkpoint, which got eight more TEST photos correct than initial ConvNeXt. These are measured differences on one split. They do not establish that the ranking would hold on another sample.")
    h("Timing and model size")
    p("CPU forward times used the same Ryzen 7 7730U, batch 16, four threads and float32, and excluded loading and metric computation. Training times refer to the selected runs, whose devices differed. Checkpoint file size includes serialized metadata and tensors. Parameter count measures the number of model weights.")

    page("5. Segmentation, integration and evidence")
    h("Semantic segmentation: where is the pet?")
    p("U-Net with a pretrained ResNet-18 encoder receives a 256 × 256 RGB photo and outputs three score maps. The encoder captures larger patterns. Skip connections bring spatial detail to the decoder. The new decoder and head restore pixel-level predictions. The selected model uses learning rate 0.0003 at epoch 3.")
    p(f"IoU divides the overlap of a prediction and the annotated region by the area covered by either. Mean IoU averages the three trimap classes. The verified U-Net reached {pct(semantic['mean_iou'])} mean IoU and {pct(semantic['pixel_accuracy'])} pixel accuracy on TEST. Border is the hardest class in that run.")
    h("Instance segmentation: boxes, masks and confidence")
    p("Mask R-CNN proposes candidate regions, then predicts a box, mask and confidence for detected pets. Box AP measures detection quality using boxes. Mask AP uses masks. AP at 0.50 uses one overlap threshold, while AP averaged from 0.50 to 0.95 measures performance across increasingly strict thresholds.")
    p("The paired comparison uses both models on the same TEST IDs, the same pet definition and a common mask grid. Qualifying instance masks are unioned. An image with no qualifying detections has an empty mask. The submission report records only verified official instance and paired evidence when it is available.")
    h("What your outputs let the team reproduce")
    story.append(table(("Repository area", "What to show at the discussion"), [
        ("src/deep_classification/models/", "ConvNeXt model factory and freeze modes."),
        ("src/deep_classification/shared/", "Transforms, configuration, trainer and initial/random search."),
        ("scripts/", "One-command GPU handoff and held-out classifier evaluator."),
        ("results/deep_classification/", "Trial plans, histories, selected checkpoints, per-image predictions and Tables 2.1 and 2.4."),
        ("notebooks/ and milestone_gui/", "Rebuild Table 2.1 from saved confusion counts and inspect example predictions."),
    ], [191,299]))

    page("6. Questions to practise aloud")
    questions = (
        ("Why compare the three models on VAL?", "VAL guides choices. The official TEST scores estimate performance after the choices are fixed."),
        ("What did you do versus the GPU teammate?", "I built the ConvNeXt model, search and handoff and audited the results. My teammate ran the GPU training. I independently reloaded the weights and performed the classifier TEST evaluation."),
        ("Why 12 trials?", "We fixed a practical budget before training. The requirement is at most 30 trials and at least five varied hyperparameters."),
        ("Why did Trial 04 win if Trial 06 tied?", "The shared rule retains the earlier equally scoring trial. Both got 713 out of 736 on VAL."),
        ("How is accuracy different from macro-F1?", "Accuracy is the fraction of photos correctly labelled. Macro-F1 gives each breed equal weight and combines false-positive and false-negative effects."),
        ("What does 94.00% mean?", "The tuned checkpoint got 3,449 of 3,669 held-out images correct. Initial ConvNeXt got 3,441."),
        ("Why does TEST accuracy fall below VAL?", "The model and tuning choices were selected using VAL. TEST is a separate set of images, so its measured score can differ."),
        ("What would you change to try another breed count?", "Update the classifier head and class-count configuration along with the label mapping and dataset checks. All targets and output dimensions must agree."),
        ("Where would you change the tuning choices?", "The shared search module defines the sample space and seed. The saved trial plan records the actual draw."),
        ("How can you show the result without a GPU?", "Run the Table 2.1 notebook. It rebuilds accuracy and macro-F1 from the saved confusion counts."),
    )
    for question, answer in questions:
        h(question)
        p(answer, "M2Small")
    h("Before the discussion")
    p("Practise tracing one photo from TEST manifest → transform → 37 logits → predicted breed → confusion count. Then open the GUI, choose one correct and one incorrect prediction, and explain what the evidence supports.")

    pdf = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=49, rightMargin=49,
                            topMargin=46, bottomMargin=56,
                            title="CSE480 Milestone 2 Discussion Guide")
    pdf.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUT)


if __name__ == "__main__":
    main()
