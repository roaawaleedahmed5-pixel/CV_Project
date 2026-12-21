"""Build Milestone 2 report evidence from saved runs, without evaluating models."""
import csv
import json
import math
from itertools import cycle
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Flowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEEP = RESULTS / "deep_classification"
TUNE = DEEP / "convnext_tiny/tune_20261221_141802"
M1 = RESULTS / "member5_final/c21"
SEM = RESULTS / "semantic"
INSTANCE = RESULTS / "instance"
OUT = ROOT / "report/CSE480_Milestone_2_Report.pdf"
BROWN = colors.HexColor("#443025")
MUTED = colors.HexColor("#755b4e")
PINK = colors.HexColor("#f1dad0")
CREAM = colors.HexColor("#fcf7f2")
GRID = colors.HexColor("#dfd0c5")
INKS = [colors.HexColor(code) for code in ("#823b5b", "#7f5836", "#456961", "#4b5f84", "#a74334")]
styles = getSampleStyleSheet()
styles.add(ParagraphStyle("M2Title", fontName="Times-Roman", fontSize=38, leading=40, textColor=BROWN, spaceAfter=15))
styles.add(ParagraphStyle("M2Heading", fontName="Times-Roman", fontSize=26, leading=28, textColor=BROWN, spaceAfter=10))
styles.add(ParagraphStyle("M2Sub", fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=BROWN, spaceBefore=8, spaceAfter=5))
styles.add(ParagraphStyle("M2Body", fontName="Helvetica", fontSize=10, leading=14, textColor=BROWN, spaceAfter=8))
styles.add(ParagraphStyle("M2Small", fontName="Helvetica", fontSize=8.3, leading=11, textColor=MUTED, spaceAfter=8))
styles.add(ParagraphStyle("M2Cell", fontName="Helvetica", fontSize=8, leading=10, textColor=BROWN))
styles.add(ParagraphStyle("M2Header", parent=styles["M2Cell"], fontName="Helvetica-Bold", textColor=colors.white))
styles.add(ParagraphStyle("M2Box", parent=styles["M2Cell"], alignment=TA_CENTER))


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value):
    return f"{float(value):.2%}"


def number(value):
    return f"{int(value):,}"


def table(head, rows, widths):
    content = [[Paragraph(escape(str(value)), styles["M2Header"]) for value in head]]
    content += [[Paragraph(escape(str(value)), styles["M2Cell"]) for value in row] for row in rows]
    result = Table(content, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BROWN),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [CREAM, colors.white]),
        ("LINEBELOW", (0, 0), (-1, -1), .35, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return result


def chart(title, series, xticks, ylimits, x_label, y_label, height=155, scatter=False):
    """Draw a chart with explicit axis units. A series is (label, points)."""
    width = 490
    left, right, low, high = 53, 472, 32, height - 45
    ymin, ymax = ylimits
    xmin, xmax = xticks[0][0], xticks[-1][0]
    graph = Drawing(width, height)
    graph.add(Rect(0, 0, width, height, fillColor=CREAM, strokeColor=None))
    graph.add(String(12, height - 16, title, fontName="Helvetica-Bold", fontSize=10, fillColor=BROWN))
    graph.add(String(12, height - 30, y_label, fontSize=7, fillColor=MUTED))
    graph.add(String(260, 5, x_label, fontSize=7, textAnchor="middle", fillColor=MUTED))
    def xy(x, y):
        return left + (x - xmin) / (xmax - xmin) * (right - left), low + (y - ymin) / (ymax - ymin) * (high - low)
    for i in range(4):
        y = ymin + i * (ymax - ymin) / 3
        _, py = xy(xmin, y)
        graph.add(Line(left, py, right, py, strokeColor=GRID, strokeWidth=.5))
        graph.add(String(left - 6, py - 2, f"{y:.1f}", fontSize=7, textAnchor="end", fillColor=MUTED))
    for x, label in xticks:
        px, _ = xy(x, ymin)
        graph.add(String(px, 17, label, fontSize=7, textAnchor="middle", fillColor=MUTED))
    for index, ((label, points), ink) in enumerate(zip(series, cycle(INKS))):
        pixels = [xy(x, y) for x, y in points]
        if not scatter and len(pixels) > 1:
            graph.add(PolyLine(pixels, strokeColor=ink, strokeWidth=1.2))
        for x, y in pixels:
            graph.add(Circle(x, y, 2, fillColor=ink, strokeColor=None))
        if label:
            graph.add(String(94 + index * 101, height - 30, label, fontSize=7, fillColor=ink))
    return graph


def architecture(label, stages, detail):
    diagram = Drawing(490, 55)
    width = 490 / len(stages)
    for i, stage in enumerate(stages):
        x = i * width
        diagram.add(Rect(x + 2, 6, width - 10, 44, rx=5, ry=5, fillColor=PINK, strokeColor=GRID))
        for j, line in enumerate(stage):
            diagram.add(String(x + (width - 6) / 2, 36 - 12*j, line, textAnchor="middle", fontSize=8, fillColor=BROWN))
        if i:
            diagram.add(Line(x - 8, 28, x + 1, 28, strokeColor=MUTED))
    return [Paragraph(label, styles["M2Sub"]), diagram, Paragraph(detail, styles["M2Small"])]


def picture(path, width, height):
    image = ImageReader(str(path))
    w, h = image.getSize()
    scale = min(width / w, height / h)
    return Image(str(path), width=w * scale, height=h * scale)


def confusion(path, labeled):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return [list(map(int, row[1:] if labeled else row)) for row in (rows[1:] if labeled else rows)]


def confusion_panel(classifiers):
    graph = Drawing(490, 260)
    for index, row in enumerate(classifiers):
        name = row["classifier"]
        matrix = confusion(ROOT / row["confusion_path"], index != 0)
        assert len(matrix) == 37 and sum(map(sum, matrix)) == 3669
        x = 5 + (index % 2) * 245
        y = 135 - (index // 2) * 128
        graph.add(String(x, y + 108, name, fontName="Helvetica-Bold", fontSize=8, fillColor=BROWN))
        graph.add(String(x + 112, y + 50, f"{100 * float(row['test_accuracy']):.2f}%", fontSize=12, fillColor=BROWN))
        for a, values in enumerate(matrix):
            total = sum(values)
            for b, count in enumerate(values):
                fill = colors.linearlyInterpolatedColor(CREAM, INKS[0], 0, 1, (count/total)**.45)
                graph.add(Rect(x + b*2.7, y + (36-a)*2.7, 2.7, 2.7, fillColor=fill, strokeColor=None))
    return graph


def tuning_table():
    runs = csv_rows(TUNE / "winner_search/search_results.csv")
    score = read_json(TUNE / "official_test/summary.json")
    selected = read_json(TUNE / "winner_search/best_trial.json")
    assert len(runs) == 12 and all(r["completion_status"] == "completed" for r in runs)
    assert selected["trial_id"] == score["trial_id"] == max(runs, key=lambda r:float(r["best_val_accuracy"]))["trial_id"]
    assert score["samples"] == 3669
    fields = ["trial_id", "lr", "weight_decay", "dropout", "label_smoothing", "augmentation_strength",
              "best_epoch", "best_val_accuracy", "selected", "test_accuracy", "test_macro_f1"]
    with (DEEP / "table_2_4_convnext_tuning.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for entry in runs:
            pick = entry["trial_id"] == selected["trial_id"]
            writer.writerow({**{k: entry[k] for k in fields[:8]}, "selected": pick,
                             "test_accuracy": score["accuracy"] if pick else "",
                             "test_macro_f1": score["macro_f1"] if pick else ""})
    return runs, score


def page_footer(canvas, doc):
    width, _ = A4
    canvas.setStrokeColor(GRID)
    canvas.line(49, 43, width-49, 43)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(49, 30, "CSE480  /  Milestone 2  /  report package")
    canvas.drawRightString(width-49, 30, str(doc.page))


def main():
    classifiers = csv_rows(DEEP / "table_2_1_classifiers.csv")
    tunes, tuned = tuning_table()
    sem = csv_rows(SEM / "table_2_2.csv")
    experiment = read_json(SEM / "experiment.json")
    instance = read_json(INSTANCE / "smoke/smoke.json")
    selected_semantic = next(r for r in sem if r["split"] == "TEST" and r["chosen"] == "True")
    assert len(classifiers) == 4 and selected_semantic["images"] == "3669"
    instance_ready = list(INSTANCE.rglob("table_2_3.csv"))
    paired_ready = list(INSTANCE.rglob("paired_iou.csv"))
    if instance_ready or paired_ready:
        raise RuntimeError("Review newly available instance evidence before regenerating this report.")

    story = []
    def paragraph(text, kind="M2Body"):
        story.append(Paragraph(text, styles[kind]))
    def section(title):
        if story:
            story.append(PageBreak())
        paragraph(title, "M2Heading")
    def caption(text):
        story.append(Spacer(1, 5))
        paragraph(text, "M2Small")

    paragraph("CSE480 · OXFORD-IIIT PET", "M2Sub")
    paragraph("Breed classification<br/>and pet segmentation", "M2Title")
    paragraph("Milestone 2 report package", "M2Heading")
    paragraph("Prepared for the team submission · Member 5 evaluation and integration")
    story.append(Spacer(1, 12))
    story.append(table(("Result", "Official TEST outcome"), [
        ["Milestone 1 reference", "90.57% accuracy · frozen Swin-Tiny plus cosine 5-NN"],
        ["Initial ConvNeXt-Tiny", "93.79% accuracy · 3,441 / 3,669 images"],
        ["Tuned ConvNeXt-Tiny", "94.00% accuracy · 93.89% macro-F1"],
        ["U-Net ResNet-18", "77.69% mean IoU · 91.84% pixel accuracy"],
        ["Mask R-CNN", "Implementation and smoke evidence available. Official VAL and TEST results pending."],
    ], [170, 320]))
    story.append(Spacer(1, 13))
    paragraph("ConvNeXt-Tiny led the initial validation comparison at 96.74%. The random search selected Trial 04 at 96.88% VAL. The tuned model classified eight additional TEST photos correctly compared with the initial checkpoint, a gain of 0.22 percentage points.")
    paragraph("Release status", "M2Sub")
    paragraph("The classifier comparison, winner tuning, and primary semantic results are available. The team still needs Mask R-CNN Table 2.3 and the paired semantic versus instance TEST comparison before releasing the final PDF and tagging m2-final.")
    paragraph("Submission companion files include a short Table 2.1 reproduction notebook and an offline visual walkthrough.")

    section("Data and experimental protocol")
    paragraph("We reused the Milestone 1 Oxford-IIIT Pet split manifests and image IDs. The dataset contains 37 breeds. The TRAIN and VAL subsets come from the official training list, while the official TEST list remained fixed.")
    story.append(table(("Split", "Images", "Use"), [
        ("TRAIN", "2,944", "Fit neural-network parameters and apply training augmentation"),
        ("VAL", "736", "Select hyperparameters and the epoch checkpoint"),
        ("TEST", "3,669", "Score the frozen classifier and segmentation choices"),
    ], [92, 65, 333]))
    caption("Image IDs and labels come from the committed manifests. The classifier evaluator checks TEST membership, label mapping and split disjointness.")
    paragraph("Classifier training", "M2Sub")
    paragraph("Three ImageNet-pretrained architectures receive 224 × 224 RGB images. TRAIN uses resize-crop, horizontal flip, rotation and brightness/contrast jitter. Validation and testing resize to 224 × 224 and use ImageNet normalization. The common trainer uses cross-entropy, AdamW, cosine learning-rate annealing, batch size 32, seed 42, a 12-epoch maximum and patience 7.")
    paragraph("The initial grid contains eight trials per architecture. It varies learning rate, weight decay and full versus final-stage fine-tuning. Each trial starts from fresh pretrained weights. The best VAL accuracy selects the epoch and the trial. A tie retains the earlier record.")
    paragraph("Segmentation and metrics", "M2Sub")
    paragraph("The semantic model uses 256 × 256 RGB images and nearest-neighbour trimap resize. The fixed trimap mapping defines pet, background and border. Pixel-wise cross-entropy trains the encoder, decoder and head. Select the learning rate and epoch on pooled VAL mean IoU.")
    paragraph("Breed accuracy counts correct images. Macro-F1 averages the 37 per-breed F1 scores. Semantic IoU divides intersection by union for each class. Mean IoU averages pet, background and border. AP is reported for boxes and masks at IoU 0.50 and averaged over 0.50–0.95 for the instance model.")
    paragraph("Hardware and timing", "M2Sub")
    paragraph("ResNet-50 and ConvNeXt-Tiny training used Member 1’s RTX 4060 laptop with CUDA AMP. Swin-Tiny training recorded CPU full precision. The semantic run used an RTX 4050 with bfloat16 AMP. The classifier TEST evaluator used a Ryzen 7 7730U CPU, float32, four threads and batch size 16. It times the forward pass separately from data loading and metrics.")

    section("Network architectures")
    for label, stages, detail in [
        ("ResNet-50 · 23,583,845 parameters", [("RGB", "3 × 224 × 224"), ("ImageNet stem", "and ResNet blocks"), ("Average pool", "2,048 features"), ("New linear head", "37 breed logits")],
         "The selected trial fine-tuned layer4 and the new classifier. Earlier stages retained their pretrained weights."),
        ("Swin-Tiny · 27,547,807 parameters", [("RGB", "3 × 224 × 224"), ("Patch embedding", "shifted-window stages"), ("Norm + pool", "768 features"), ("New linear head", "37 breed logits")],
         "The selected trial fine-tuned the final feature stage and classification head. The Milestone 1 variant freezes the backbone, removes the classifier and sends 768 features to cosine 5-NN. That backbone has 27,519,354 parameters."),
        ("ConvNeXt-Tiny · 27,848,581 parameters", [("RGB", "3 × 224 × 224"), ("ConvNeXt stages", "96 → 768 channels"), ("Average pool + norm", "768 features"), ("New linear head", "37 breed logits")],
         "The selected initial and tuned trials fine-tuned the full ImageNet model. The 1,000-class projection was replaced with a 37-breed projection. The winner used zero dropout."),
        ("U-Net ResNet-18 · 12,511,715 parameters", [("RGB", "3 × 256 × 256"), ("ImageNet ResNet-18", "encoder + skips"), ("New U-Net decoder", "four upsampling blocks"), ("New 1 × 1 head", "3 × 256 × 256")],
         "The encoder, decoder and head all trained. Bilinear upsampling brings the three score maps to 256 × 256."),
        (f"Mask R-CNN ResNet-50 FPN · {number(instance['parameters']['total'])} parameters in smoke", [("RGB", "resize + pad"), ("COCO ResNet-50", "FPN + RPN"), ("RoIAlign", "box and mask heads"), ("New pet heads", "boxes, scores, masks")],
         "The stem and layer1 are frozen. Later ResNet blocks, FPN, RPN and region heads are fine-tuned. New predictors use pet and background classes. Output masks and boxes map back to the input image grid."),
    ]:
        story.extend(architecture(label, stages, detail))

    section("Classifier comparison")
    story.append(table(("Table 2.1", "VAL", "TEST", "Macro-F1", "Parameters", "Size", "Train", "CPU forward"), [
        [r["classifier"], pct(r["val_accuracy"]), pct(r["test_accuracy"]), pct(r["test_macro_f1"]),
         number(r["parameters"]), f"{int(r['size_bytes'])/2**20:.2f} MiB",
         f"{float(r['training_seconds'])/60:.2f} min" if float(r["training_seconds"]) else "Frozen",
         f"{float(r['inference_ms_per_image']):.2f} ms" if r["inference_ms_per_image"] else "See note"]
        for r in classifiers
    ], [116, 43, 43, 52, 67, 55, 58, 56]))
    caption("ConvNeXt-Tiny led initial TEST by one image over Swin-Tiny, with 3,441 versus 3,440 correct. All deep checkpoints exceeded 90.57% TEST accuracy from Milestone 1. The one-image difference does not establish a stable ranking across new samples.")
    paragraph("Size is complete checkpoint size for the deep classifiers. For the frozen pipeline it is backbone parameter storage plus the TRAIN cache. CPU forward time is averaged per image. Legacy baseline timing recorded 125.12 ms per TEST image for extraction and 0.481 ms per VAL image for cached voting. These timing boundaries and devices differ.")
    story.append(confusion_panel(classifiers))
    caption("Figure 1. Official TEST confusion matrices. Rows are annotated breeds and columns are predictions. Color intensity encodes the share within each actual breed. All deep classifiers place more predictions on the correct diagonal than the frozen baseline.")

    section("Training and validation curves")
    curve_sources = [
        ("ResNet-50 · Trial 03", DEEP / "resnet50/initial_search/trial_03/history.csv"),
        ("Swin-Tiny · Trial 01", DEEP / "swin_tiny/initial_search/trial_01/history.csv"),
        ("ConvNeXt-Tiny · Trial 02", DEEP / "convnext_tiny/run_20261219_174025/initial_search/trial_02/history.csv"),
        ("Tuned ConvNeXt-Tiny · Trial 04", TUNE / "winner_search/trial_04/history.csv"),
    ]
    for label, path in curve_sources:
        rows = csv_rows(path)
        series = [(name, [(int(r["epoch"]), 100*float(r[field])) for r in rows])
                  for name, field in (("TRAIN", "train_accuracy"), ("VAL", "val_accuracy"))]
        low = min(100*float(r["train_accuracy"]) for r in rows)
        story.append(chart(label, series, [(e, str(e)) for e in (1, 4, 7, 10, 12)],
                           (math.floor(low/10)*10, 100), "Epoch", "Accuracy (%)", height=132))
        story.append(Spacer(1, 4))
    caption("Figure 2. The saved classifier histories show rapid early learning and subsequent plateaus. The epoch with highest VAL accuracy provides each frozen checkpoint. Full convergence on TRAIN does not determine the selected epoch.")

    section("ConvNeXt-Tiny winner tuning")
    story.append(table(("Table 2.4", "LR", "Weight decay", "Dropout", "Smoothing", "Augment", "Epoch", "VAL"), [
        [r["trial_id"], r["lr"], r["weight_decay"], r["dropout"], r["label_smoothing"],
         r["augmentation_strength"], r["best_epoch"], pct(r["best_val_accuracy"])]
        for r in tunes
    ], [62, 61, 72, 55, 62, 58, 50, 70]))
    caption("The seed-42 random plan sampled 12 unique combinations over five hyperparameters. Full fine-tuning and batch size 32 were fixed. Runs started from ImageNet weights and used the same data splits. The 12 runs totalled 112.8 recorded GPU minutes.")
    paragraph("Selected trial 04 tied trial 06 at 713/736 on VAL. The earlier-trial rule selected trial 04 at epoch 10. It used 0.0001 learning rate, 0.003 weight decay, zero dropout, 0.1 label smoothing and 1.0 augmentation strength.")
    story.append(table(("Frozen tuned checkpoint", "Official TEST accuracy", "Official TEST macro-F1", "Correct"), [
        [tuned["trial_id"], pct(tuned["accuracy"]), pct(tuned["macro_f1"]), f"{number(tuned['correct'])} / 3,669"]
    ], [158, 110, 120, 102]))
    caption("Only Trial 04 has a tuned TEST result. It improved the initial model by one correct VAL prediction and eight correct TEST predictions.")

    section("Validation by tuning setting")
    tuning_fields = (
        ("lr", "Learning rate"), ("weight_decay", "Weight decay"), ("dropout", "Dropout"),
        ("label_smoothing", "Label smoothing"), ("augmentation_strength", "Augmentation strength"),
    )
    for field, label in tuning_fields:
        values = sorted({float(row[field]) for row in tunes})
        points = [(values.index(float(r[field])), 100 * float(r["best_val_accuracy"])) for r in tunes]
        story.append(chart(label, [("", points)], [(i, f"{v:g}") for i,v in enumerate(values)],
                           (95.4, 97.2), label, "Best VAL accuracy (%)", height=117, scatter=True))
        story.append(Spacer(1, 3))
    caption("Figure 3. Each point is one trial. Overlapping points share the same setting and score. Because settings vary jointly, spread at a fixed setting includes variation from other hyperparameters.")

    section("Semantic segmentation")
    story.append(table(("Table 2.2", "LR", "Epoch", "Mean IoU", "Pet", "Background", "Border", "Pixel acc."), [
        [r["split"] + (" selected" if r["chosen"] == "True" else ""), r["learning_rate"], r["epoch"],
         *[pct(r[k]) for k in ("mean_iou", "pet_iou", "background_iou", "border_iou", "pixel_accuracy")]]
        for r in sem
    ], [75, 54, 48, 69, 56, 70, 55, 63]))
    caption("The selected checkpoint is epoch 3 at learning rate 0.0003. It achieved 77.69% mean IoU and 91.84% pixel accuracy on TEST. Border IoU was 55.83%, lower than pet and background IoU.")
    paragraph(f"The U-Net has {number(experiment['params'])} trainable parameters. The selected checkpoint accumulated 54.31 seconds of training. Mean inference time was 1.34 ms/image on selected VAL and 1.62 ms/image on TEST on Member 2’s RTX 4050.")
    story.append(picture(SEM / "learning_curves.png", 472, 214))
    caption("Figure 4. Member 2’s learning curves document both learning rates and the validation checkpoint choice.")

    section("Predictions and instance handoff")
    story.append(picture(SEM / "predictions.png", 488, 315))
    caption("Figure 5. U-Net predictions beside annotated trimaps. Border errors are visible around thin or low-contrast regions.")
    paragraph("Classifier examples", "M2Sub")
    gui = ROOT / "milestone_gui/milestone2-data.js"
    example_data = json.loads(gui.read_text(encoding="utf-8").split("=",1)[1].strip().rstrip(";"))
    examples = [example_data["examples"][i] for i in (0, 2, 4)]
    gallery = []
    for sample in examples:
        path = ROOT / "milestone_gui" / sample["image"]
        actual = sample["actual"].replace("_"," ")
        guess = sample["predictions"]["Tuned ConvNeXt"].replace("_"," ")
        gallery.append([picture(path, 149, 94), Paragraph(escape(f"Actual {actual} · Predicted {guess}"), styles["M2Cell"])])
    story.append(Table([gallery], colWidths=[163]*3, hAlign="LEFT"))
    caption("Figure 6. Three actual TEST photos from the saved prediction files show both correct and incorrect breed classifications.")
    paragraph("Table 2.3 and paired IoU", "M2Sub")
    paragraph("The integrated Mask R-CNN branch includes the detector, target checks and a four-photo TRAIN smoke run. The saved smoke loss decreased and checkpoint reload matched. Official validation choices, box and mask AP, TEST timing and paired pet IoU are pending.")
    paragraph("The paired protocol uses the same official image IDs, a 256 × 256 grid, the pet-only trimap target and nearest-neighbour mask resizing. The instance rule unions qualifying masks; a photo without a qualifying detection has an empty prediction.")

    section("Accuracy and cost")
    initial_paths = [path for _, path in curve_sources[:3]]
    initial_series = []
    for label,path in zip(("ResNet-50","Swin-Tiny","ConvNeXt-Tiny"),initial_paths):
        grid = csv_rows(path.parent.parent / "search_results.csv")
        initial_series.append((label, [(math.log10(float(r["training_duration_seconds"])),
                                100*float(r["best_val_accuracy"])) for r in grid]))
    initial_series.append(("ConvNeXt tuned", [(math.log10(float(r["training_duration_seconds"])),
                           100*float(r["best_val_accuracy"])) for r in tunes]))
    story.append(chart("Milestone 2 classifier trials · 8 per model + 12 tuned", initial_series,
                      [(2,"100"),(3,"1,000"),(4,"10,000"),(5,"100,000")], (94.5,98.0),
                      "Run duration (seconds, log scale)", "Best VAL accuracy (%)", height=224, scatter=True))
    caption("Figure 7. Each dot is a completed trial. Training latency groups reflect different hardware and precision. Use the common CPU TEST times in Table 2.1 when comparing classifier forward speed.")
    m1_scores = csv_rows(M1 / "val_grid.csv")
    m1_cost = csv_rows(M1 / "val_classifier_cost.csv")
    lookup = {(r["feature_set"],r["distance"],r["k"]): float(r["val_accuracy"]) for r in m1_scores}
    points = [(float(r["evaluation_ms_per_image"]),100*lookup[r["feature_set"],r["distance"],r["k"]]) for r in m1_cost]
    assert len(points) == 72
    max_ms = max(1, math.ceil(max(x for x,_ in points)))
    story.append(chart("Milestone 1 C21 · 72 cached K-NN settings", [("",points)],
                      [(0,"0"),(max_ms/2,f"{max_ms/2:g}"),(max_ms,str(max_ms))], (0,100),
                      "Cached prediction time (ms/image)", "VAL accuracy (%)", height=205, scatter=True))
    caption("Figure 8. Every timed C21 K-NN setting is shown. The plotted timing covers cached features, so the high-scoring Swin configurations still require a separate extraction pass.")
    paragraph("The timing plots describe distinct operations. Fine-tuning time and cached K-NN prediction time have separate scales and workload definitions. Semantic and instance performance use IoU and AP.")

    section("Preprocessing, selection and mask costs")
    prep = csv_rows(RESULTS / "preprocessing/final_study/table_1_1_preprocessing.csv")
    prep_points = [(float(r["val_extraction_ms_per_image"]), 100 * float(r["original_accuracy"])) for r in prep]
    prep_max = math.ceil(max(x for x, _ in prep_points))
    story.append(chart(f"Milestone 1 preprocessing · {len(prep_points)} recipes", [("", prep_points)],
                       [(0, "0"), (prep_max / 2, f"{prep_max / 2:g}"), (prep_max, str(prep_max))],
                       (0, 15), "VAL extraction time (ms/image)", "1-NN VAL accuracy (%)", height=157, scatter=True))
    caption("Figure 9. Standard Euclidean 1-NN scores measure the effect of preprocessing while the classifier stays fixed.")
    mrmr = csv_rows(M1 / "table_1_4_mrmr.csv")
    selection = [(float(r["selection_seconds"]), 100 * float(r["val_accuracy"])) for r in mrmr]
    story.append(chart("Milestone 1 mRMR · 20, 50 and 100 features", [("", selection)],
                       [(0, "0"), (20, "20"), (40, "40")], (80, 92),
                       "TRAIN selection time (seconds)", "VAL accuracy (%)", height=157, scatter=True))
    caption("Figure 10. More selected columns took longer and improved VAL accuracy across the recorded mRMR settings.")
    semantic_series = [
        ("LR 0.0003", [(float(r["cumulative_train_s"]), 100*float(r["mean_iou"])) for r in sem
                       if r["split"] == "VAL" and float(r["learning_rate"]) == 0.0003]),
        ("LR 0.001", [(float(r["cumulative_train_s"]), 100*float(r["mean_iou"])) for r in sem
                      if r["split"] == "VAL" and float(r["learning_rate"]) == 0.001]),
    ]
    story.append(chart("Milestone 2 U-Net · both primary learning rates", semantic_series,
                       [(0, "0"), (60, "60"), (120, "120")], (60, 80),
                       "Cumulative training time (seconds)", "VAL mean IoU (%)", height=157))
    caption("Figure 11. U-Net reached its highest primary validation IoU early at the lower learning rate. The Mask R-CNN cost and accuracy points require the completed instance run.")

    section("Discussion and Member 5 contribution")
    paragraph("ConvNeXt-Tiny improved over the frozen Swin cosine 5-NN baseline. Its tuned checkpoint gained eight correct TEST predictions over the initial model. That modest difference and the small gap between initial ConvNeXt and Swin should be interpreted in light of one fixed split and one seed. The same-device timing comparison helps separate inference cost from training hardware.")
    paragraph("What Member 5 did", "M2Sub")
    paragraph("Member 5 implemented the ConvNeXt-Tiny breed classifier, its freeze modes and GPU runner. Member 5 defined and tested the randomized five-setting search, prepared the one-command handoffs and verified the returned training plans and checkpoints. Member 1 provided the GPU and executed the ConvNeXt training runs.")
    paragraph("Member 5 ran one official TEST pass per frozen classifier checkpoint. This included ResNet-50, Swin-Tiny, initial ConvNeXt-Tiny and the tuned ConvNeXt-Tiny. The evaluator checked checkpoint metadata and TEST manifest membership, recorded per-image predictions and generated confusion counts. Member 5 independently recomputed the accuracy and macro-F1 used in Tables 2.1 and 2.4.")
    paragraph("Member 5 assembled the reproducible Table 2.1 notebook, wrote the classifier evaluation and cost discussion, and extended the offline GUI to show classifier comparisons, tuning, example TEST predictions, and semantic masks.")
    story.append(table(("Owner", "Contribution"), [
        ("Member 1", "Shared data handoff, ResNet-50 classifier, initial grid, and execution of Member 5’s GPU training."),
        ("Member 2", "U-Net semantic segmentation, Table 2.2, validation variants and saved TEST masks for the paired comparison."),
        ("Member 3", "Mask R-CNN model, trimap targets, evaluation implementation and smoke evidence. Official results pending."),
        ("Member 4", "Swin-Tiny classifier and shared deep-classifier training protocol."),
        ("Member 5", "ConvNeXt model and tuning, official classifier evaluation, Tables 2.1 and 2.4, demo and integration."),
    ], [85,405]))
    caption("Contribution statements follow the team plan and available run evidence. The release checklist tracks the remaining instance and report requirements.")

    pdf = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=49, rightMargin=49,
                            topMargin=46, bottomMargin=56, title="CSE480 Milestone 2 Report Package")
    pdf.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    print(OUT)


if __name__ == "__main__":
    main()
