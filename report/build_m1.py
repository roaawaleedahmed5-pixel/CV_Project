"""Rebuild the Milestone 1 report and consolidated CSV tables from repo evidence."""

import csv
from io import BytesIO
import json
from pathlib import Path

from PIL import Image as Bitmap
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
C21 = RESULTS / "member5_final" / "c21"
OUT = ROOT / "report"
CHOCOLATE = colors.HexColor("#443025")
ALOEWOOD = colors.HexColor("#7f5836")
MILK_TEA = colors.HexColor("#aa7f66")
SAKURA = colors.HexColor("#ec9c9d")
MISTY_ROSE = colors.HexColor("#f2cfca")
PAPER = colors.HexColor("#fbf6f0")
CARD = colors.HexColor("#fffaf5")
BORDER = colors.HexColor("#e6d4c7")
MUTED = colors.HexColor("#755b4e")
DISPLAY = "Times-Roman"
georgia = Path("C:/Windows/Fonts/georgia.ttf")
if georgia.is_file():
    pdfmetrics.registerFont(TTFont("Georgia", str(georgia)))
    DISPLAY = "Georgia"
LABELS = {
    "colour": "Colour", "lbp": "LBP", "glcm": "GLCM", "hog": "HOG",
    "pooled_hog": "Pooled HOG", "all_handcrafted": "All handcrafted",
    "backbone": "Swin-Tiny", "bovw": "SIFT BoVW", "all": "ALL",
}
RECIPES = [
    "Resize only", "Mean 3x3", "Gaussian 7x7, sigma 1", "Median 3x3",
    "Histogram equalisation", "Contrast stretch", "Image z-score",
    "Resize only", "Resize only", "Mean 3x3", "Gaussian 3x3, sigma 0.5",
    "Median 3x3", "Contrast stretch", "Histogram equalisation", "Image z-score",
    "Contrast stretch", "Gaussian 3x3, sigma 0.5", "Gaussian 7x7, sigma 1",
    "Mild Gaussian + contrast", "Median + contrast", "Mean + contrast",
    "Median 3x3", "Mild Gaussian",
]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pct(value):
    return f"{100 * float(value):.2f}"


def hardware(cpu):
    for code, label in (("Model 183", "Intel 06_B7"), ("Model 186", "Intel 06_BA"),
                        ("Model 158", "Intel 06_9E"), ("Model 80", "AMD 19_50")):
        if code in cpu:
            return label
    return cpu


def consolidate_tables():
    preproc = read_csv(ROOT / "features/handcrafted/round3/comparison_all_rounds.csv")
    for row in preproc:
        row["recipe"] = RECIPES[int(row["config"][1:])]
        row["val_extraction_ms_per_image"] = float(row["val_extraction_seconds"]) * 1000 / int(row["val_count"])
    write_csv(RESULTS / "preprocessing/final_study/table_1_1_preprocessing.csv", preproc)
    extraction = read_csv(C21 / "val_extraction_cost.csv")
    classifier = read_csv(C21 / "val_classifier_cost.csv")
    subsets = read_csv(C21 / "table_1_4_mrmr.csv")
    protocol = json.loads((C21 / "protocol.json").read_text(encoding="utf-8"))
    costs = []
    def cost(stage, name, k="", distance="", val_ms="", seconds="", train_bytes="", val_bytes="",
             processor="", boundary="", source=""):
        costs.append(dict(stage=stage, feature_set=name, k=k, distance=distance,
                          val_ms_per_image=val_ms, selection_seconds=seconds,
                          train_matrix_bytes=train_bytes, val_matrix_bytes=val_bytes,
                          processor=processor, boundary=boundary, source=source))
    for row in extraction:
        cost("extraction", row["feature_set"], val_ms=row["val_extraction_ms_per_image"],
             train_bytes=row["train_feature_bytes"], val_bytes=row["val_feature_bytes"],
             processor=row["processor"], boundary=row["timing_boundary"], source=row["source"])
    for row in subsets:
        k = int(row["selected_features"])
        cost("selection", "all", k=k, seconds=row["selection_seconds"],
             train_bytes=2944 * k * 4, val_bytes=736 * k * 4, processor=protocol["processor"],
             boundary="mRMR library call. Byte counts describe selected float32 matrices.",
             source="results/member5_final/c21/val_mrmr.csv")
    for row in classifier:
        cost("classification", row["feature_set"], k=row["k"], distance=row["distance"],
             val_ms=row["evaluation_ms_per_image"], train_bytes=row["train_feature_bytes"],
             val_bytes=row["val_feature_bytes"], processor=protocol["processor"],
             boundary=protocol["timing_boundary"], source="results/member5_final/c21/val_classifier_cost.csv")
    write_csv(C21 / "table_1_5_costs.csv", costs)
    return preproc, extraction, classifier, subsets


STYLES = {
    "kicker": ParagraphStyle("Kicker", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=ALOEWOOD),
    "title": ParagraphStyle("Title", fontName=DISPLAY, fontSize=33, leading=36, textColor=CHOCOLATE, spaceAfter=13),
    "heading": ParagraphStyle("Heading", fontName=DISPLAY, fontSize=24, leading=29, textColor=CHOCOLATE, spaceAfter=12),
    "sub": ParagraphStyle("Sub", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=ALOEWOOD, spaceBefore=9, spaceAfter=5),
    "body": ParagraphStyle("Body", fontName="Helvetica", fontSize=10, leading=14, alignment=TA_LEFT, textColor=CHOCOLATE, spaceAfter=9),
    "caption": ParagraphStyle("Caption", fontName="Helvetica", fontSize=9, leading=12, textColor=MUTED, spaceBefore=6, spaceAfter=12),
}


def table(rows, widths, size=8.5):
    item = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    item.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), CHOCOLATE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("TEXTCOLOR", (0, 1), (-1, -1), CHOCOLATE),
        ("FONTSIZE", (0, 0), (-1, -1), size), ("LEADING", (0, 0), (-1, -1), size + 2),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [CARD, colors.HexColor("#f6e5dc")]),
        ("LINEBELOW", (0, 0), (-1, 0), 2, SAKURA),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return item


def footer(canvas, doc):
    canvas.setFillColor(PAPER)
    canvas.rect(0, 0, *A4, stroke=0, fill=1)
    canvas.setFillColor(CHOCOLATE)
    canvas.rect(0, A4[1] - 8, A4[0], 8, stroke=0, fill=1)
    canvas.setFillColor(SAKURA)
    canvas.rect(47, A4[1] - 8, 64, 8, stroke=0, fill=1)
    canvas.setStrokeColor(BORDER)
    canvas.line(47, 43, A4[0] - 47, 43)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(47, 29, "Ain Shams University  /  CSE480 Machine Vision  /  Fall 2026")
    canvas.drawRightString(A4[0] - 47, 29, str(doc.page))


def build():
    preproc, extraction, classifier, subsets = consolidate_tables()
    feature_sets = read_csv(C21 / "table_1_2_feature_sets.csv")
    grid = read_csv(C21 / "table_1_3_knn_grid.csv")
    story = []

    def text(value, style="body"):
        story.append(Paragraph(value, STYLES[style]))

    def page(title, category="MILESTONE 1"):
        if story:
            story.append(PageBreak())
        text(category, "kicker")
        story.append(Spacer(1, 6))
        text(title, "heading")

    def tab(rows, widths, size=8.5):
        story.append(table(rows, widths, size))
        story.append(Spacer(1, 8))

    def result_callout(value):
        item = Table([[Paragraph(value, STYLES["body"])]], colWidths=[495], hAlign="LEFT")
        item.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), MISTY_ROSE),
            ("LINEBEFORE", (0, 0), (0, 0), 3, MILK_TEA),
            ("LEFTPADDING", (0, 0), (-1, -1), 13),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ]))
        story.extend([item, Spacer(1, 11)])

    def figure(relative, caption, max_height=560, crop=None, hide=None):
        path = ROOT / relative
        with Bitmap.open(path) as img:
            if crop is not None:
                img = img.crop((0, crop[0], img.width, crop[1]))
                if hide is not None:
                    img.paste("white", hide)
            scale = min(498 / img.width, max_height / img.height)
            width, height = img.width * scale, img.height * scale
            if crop is None:
                source = str(path)
            else:
                source = BytesIO()
                img.save(source, format="PNG")
                source.seek(0)
        story.append(Image(source, width=width, height=height))
        text(caption, "caption")

    text("MACHINE VISION  /  FALL 2026", "kicker")
    story.append(Spacer(1, 18))
    text("Pet Breed Classification<br/>Milestone 1", "title")
    text("Ain Shams University / Faculty of Engineering / Mechatronics Engineering")
    result_callout("<b>90.57% on official TEST</b><br/>Swin-Tiny features with cosine K-NN, K=5. The classifier predicted the correct breed for 3,323 of 3,669 photos.")
    text("Summary", "sub")
    text("We compared handcrafted descriptors, a frozen Swin-Tiny backbone and SIFT Bag of Visual Words on 37 Oxford-IIIT Pet breeds. We classified the cached feature vectors with NumPy nearest neighbours and selected settings on validation data. The official TEST split contained 3,669 images.")
    tab([["Feature set", "Columns", "VAL accuracy", "TEST accuracy"],
         ["All handcrafted (C21)", "1,978", "13.04%", "8.91%"],
         ["Swin-Tiny", "768", "91.03%", "90.57%"],
         ["SIFT BoVW", "100", "9.51%", "9.08%"],
         ["ALL (C21)", "2,846", "84.24%", "84.00%"],
         ["mRMR subset of ALL", "100", "89.67%", "89.26%"]], [190, 70, 110, 125], 10)
    text("Swin-Tiny with cosine distance and five neighbours had the highest VAL accuracy and scored 3,323 correct on TEST. The full concatenation scored lower. Selecting 100 columns from ALL recovered 5.26 percentage points on TEST, and every selected column came from Swin-Tiny.")
    text("C21, a 64 x 64 resize followed by median filtering, was chosen for the primary handcrafted pipeline with 86/736 correct under validation 1-NN. The separate 128 x 128 comparison reached 57.78% TEST accuracy with full ALL, and matched the C21 subset result after mRMR retained the same Swin coordinates.")
    text("The summary table reports tuned K-NN. The mRMR row reuses the full ALL setting (cosine, K=15).", "caption")

    page("Data and experimental protocol")
    text("Oxford-IIIT Pet contains labelled photographs of 37 cat and dog breeds. The team split the official trainval set by breed with seed 42 and preserved the official TEST membership. Labels are the official class ID minus one (0-36). Every cache is checked against the shared image-ID and label order.")
    tab([["Split", "Images", "Use"], ["TRAIN", "2,944", "Fit vocabulary, scaling, selector and reference set"],
         ["VAL", "736", "Select preprocessing, vocabulary, distance, K and subset size"],
         ["TEST", "3,669", "Score the frozen settings"]], [75, 65, 355], 9)
    text("Feature files and dictionary", "sub")
    text("Each split has a float32 image-by-feature .npy matrix, IDs and integer labels. The ALL block order is colour, LBP, GLCM, HOG, pooled HOG, Swin and BoVW. The JSON dictionary contains one object per column with a zero-based index, name, method, computation, preprocessing and resolution. Combined dictionaries add source_block and shift indices to the global order.")
    text("The loader checks saved IDs and labels against the manifest before concatenation. The C21 ALL matrices have shapes (2,944, 2,846), (736, 2,846), and (3,669, 2,846) for TRAIN, VAL, and TEST.")
    text("Training and evaluation", "sub")
    text("We used TRAIN column means and population standard deviations for every split. Constant columns use scale 1. Euclidean 1-NN predicts the closest TRAIN label. K-NN uses uniform votes and picks the nearest example from the tied classes. Exact distance ties follow TRAIN order. Cosine defines distance zero for two zero vectors and one for a zero/nonzero pair.")
    text("We searched K in {3, 5, 9, 15} with Euclidean or cosine distance. Accuracy ties on VAL favoured smaller K, then Euclidean. Macro-F1 weights all 37 breeds equally. The confusion matrices use true breed IDs on rows and predicted IDs on columns.")
    text("The eight K-NN settings were evaluated for each of nine feature sets, giving 72 validation trials per recipe. A separate Euclidean 1-NN run provided a reference for each representation.")
    text("Runs used CPU hardware recorded in Table 1.5 and the extraction handoffs. Split and BoVW sampling seed was 42. The NumPy classifier and greedy mRMR are deterministic for the frozen arrays. Timing was measured per run and excludes disk I/O where stated.")

    page("Handcrafted feature methods")
    text("Shared preparation", "sub")
    text("The baseline applies bicubic stretch to 128 x 128. The study varied mean, Gaussian and median filtering, histogram equalisation, contrast stretching, per-image intensity z-score and resolution. Resize precedes filtering. The frozen C21 pipeline uses a 64 x 64 resize and a channel-wise 3 x 3 median with reflection padding.")
    tab([["Block", "C21 columns", "Configuration"], ["Colour", "88", "24 moments and 64 histogram bins"],
         ["LBP", "50", "Global plus 2 x 2 grid, radius 1, 8 neighbours"],
         ["GLCM", "40", "16 levels, two distances, four directions, five statistics"],
         ["HOG", "1,764", "8-pixel cells, 9 bins, 2 x 2 blocks, stride 1"],
         ["Pooled HOG", "36", "Mean of corresponding positions across HOG blocks"]], [95, 73, 327], 9)
    text("Colour", "sub")
    text("For each RGB and HSV channel we compute the mean, population standard deviation, skewness and Pearson kurtosis. R, G, B and hue each contribute a normalised 16-bin histogram. The signed z-score experiment uses signed RGB moments, clips histogram inputs to [-3, 3], and maps that range to [0, 1] before HSV conversion.")
    text("Texture", "sub")
    text("Rotation-invariant uniform LBP counts relative neighbour brightness patterns in the whole image and four cells. GLCM counts grey-level pairs at offsets 1 and 2 in directions 0, 45, 90 and 135 degrees. Each symmetric, normalised matrix contributes contrast, homogeneity, energy, correlation and entropy.")
    text("Gradients", "sub")
    text("HOG computes centred brightness differences in the interior and one-sided differences at the boundary. Pixels vote by magnitude into neighbouring unsigned orientation bins. Each overlapping block is L2-normalised and flattened. Pooled HOG averages corresponding block positions to summarise orientations across the image.")

    page("Frozen transformer and visual words")
    text("Swin-Tiny", "sub")
    text("Torchvision Swin-Tiny used IMAGENET1K_V1 pretrained weights and the supplied transform. The shorter side is resized to 232 pixels, followed by a 224 x 224 centre crop and ImageNet channel normalisation. The classification head was replaced by Identity. The remaining 27,519,354 parameters were frozen, with zero trainable parameters. Normalisation and spatial average pooling produce a 768-value vector.")
    figure("results/backbone_descriptor/swin_architecture.png",
           "Figure 1. Observed Swin-Tiny stages. Patch embedding and three patch merges reduce the spatial grid while expanding the channel count.", 175)
    text("SIFT Bag of Visual Words", "sub")
    text("We stretch RGB to 224 x 224, convert to greyscale and extract 128-value OpenCV SIFT vectors. A seed-42 sample uses up to 200 descriptors per TRAIN image, then retains 30,000 TRAIN descriptors for k-means. We compared 100, 200 and 500 words on VAL and selected 100 after it tied with 200 under 1-NN. Each local descriptor votes for its closest centre. The stored histogram is L1-normalised, with a zero vector for images without detections.")
    text("OpenCV SIFT used three octave layers, contrast threshold 0.04, edge threshold 10 and sigma 1.6. Vocabulary fitting used k-means++ with two attempts and stopped at 20 iterations or epsilon 0.1. The 100- and 200-word candidates each reached 51/736 on VAL, while the 500-word candidate reached 42/736.")
    text("These two branches use their own transformations and reuse the same caches in the C21 and 128 x 128 comparisons.")

    page("Table 1.1  Preprocessing study", "RESULTS")
    entries = [["ID", "Recipe", "Size", "Columns", "1-NN %", "Balanced %", "ms/image"]]
    entries += [[r["config"], r["recipe"], r["resolution"], r["features"], pct(r["original_accuracy"]),
                 pct(r["balanced_accuracy"]), f'{r["val_extraction_ms_per_image"]:.2f}'] for r in preproc]
    tab(entries, [43, 166, 44, 61, 62, 67, 52], 8)
    text("C00-C08 form the one-change study. Later rounds explore resolution, parameters and interactions. Round 1 timings exclude cached colour computation. Later timings include all five descriptors. The rows have different timing boundaries and should be interpreted accordingly.", "caption")
    text("C21 had the highest standard 1-NN validation accuracy. C07 reached 18.48% with supplementary family balancing, which weights each family by the inverse square root of active width. The final classification protocol uses standard scaling. TEST did not inform this selection.")

    page("Preprocessing examples 1 of 2", "FIGURES")
    figure("results/preprocessing/final_study/before_after_Bombay_125.png",
           "Figure 2a. Original TRAIN photograph, C00 resize reference, three filters and histogram equalisation. Histograms show per-channel pixel intensity.", 620, (0, 1658), (0, 1651, 600, 1658))
    page("Preprocessing examples 2 of 2", "FIGURES")
    figure("results/preprocessing/final_study/before_after_Bombay_125.png",
           "Figure 2b. Contrast stretching, intensity normalisation, two resize settings and C21. The z-score photograph is mapped for display. Its histogram shows signed z-scores.", 620, (1649, 3003), (600, 0, 1170, 9))
    page("Preprocessing accuracy", "FIGURES")
    figure("results/preprocessing/final_study/accuracy_comparison.png",
           "Figure 3. VAL 1-NN accuracy over the recorded preprocessing sweep. The balanced curve is an exploratory variant of the distance calculation.", 350)
    text("The standard comparison favoured C21. The balanced C07 result was only three correct predictions above the balanced C00 result on the same 736 images. The sweep does not establish statistical significance, and repeated validation comparisons can favour configurations specific to this split.")

    page("Table 1.2  Feature sets", "RESULTS")
    entries = [["Input", "Cols", "Classifier", "VAL acc.", "VAL F1", "TEST acc.", "TEST F1"]]
    entries += [[LABELS[r["feature_set"]], r["features"], r["classifier"], pct(r["val_accuracy"]),
                 pct(r["val_macro_f1"]), pct(r["test_accuracy"]), pct(r["test_macro_f1"])]
                for r in feature_sets]
    tab(entries, [106, 45, 70, 66, 61, 76, 71], 8.5)
    text("Accuracy and macro-F1 are percentages. Each feature set has two rows, Euclidean 1-NN and its VAL-tuned K-NN. Confusion matrices are shown for tuned K-NN and supplied as CSV for both classifiers.", "caption")
    text("The backbone dominated the handcrafted and BoVW blocks. Concatenation changes distance geometry because each wide block contributes many standardised coordinates. In the supplementary matched evaluation, ALL reached 57.78% TEST with 9,182 columns at 128 x 128, versus 84.00% with 2,846 C21 columns. This is consistent with width affecting distance, while resolution, filtering and descriptor content also changed.")

    page("Table 1.3  K-NN validation grid", "RESULTS")
    entries = [["Input", "Distance", "K=3", "K=5", "K=9", "K=15", "Selected", "TEST %"]]
    for name in LABELS:
        for distance in ("euclidean", "cosine"):
            group = [r for r in grid if r["feature_set"] == name and r["distance"] == distance]
            winner = next((r for r in group if r["test_accuracy"]), None)
            entries.append([LABELS[name], distance.title(), *(pct(r["val_accuracy"]) for r in group),
                            winner["k"] if winner else "", pct(winner["test_accuracy"]) if winner else ""])
    tab(entries, [104, 77, 46, 46, 46, 46, 64, 66], 8.5)
    text("The four grid columns report VAL accuracy in percent. Each feature set has one chosen K and distance. TEST accuracy appears only beside that setting.", "caption")
    text("Cosine was selected for eight of nine C21 feature sets, including Swin-Tiny (K=5) and ALL (K=15). Pooled HOG selected Euclidean K=5 under the tie rule. The optimum neighbour count varied with the representation.")
    page("Accuracy by neighbour count", "FIGURES")
    figure("results/member5_final/c21/val_accuracy_by_k.png",
           "Figure 4. Validation curves for the nine C21 feature sets. Each panel has its own vertical scale to show differences across settings.", 610)

    page("Table 1.4  mRMR feature selection", "RESULTS")
    text("We fit mrmr-selection 0.2.8 on raw TRAIN columns of ALL, excluding constant columns. The greedy score divides ANOVA F relevance by average absolute Pearson redundancy with already selected columns. Classification uses original selected feature values with TRAIN scaling. All subsets use cosine K-NN with K=15, the setting frozen for full ALL.")
    entries = [["Keep", "VAL %", "TEST %", "Selection (s)", "Selected origin"]]
    entries += [[r["selected_features"], pct(r["val_accuracy"]), pct(r["test_accuracy"]),
                 f'{float(r["selection_seconds"]):.2f}', "Swin-Tiny only"] for r in subsets]
    tab(entries, [60, 72, 75, 111, 177], 9)
    figure("results/member5_final/c21/val_mrmr_accuracy.png",
           "Figure 5. VAL accuracy increased with subset size. The 100-column subset was chosen on VAL before TEST scoring.", 285)
    text("The 100-column subset retained 3.51% of C21 ALL columns and gained 5.26 percentage points in TEST accuracy. The baseline and C21 searches chose the same Swin coordinates. Full Swin-Tiny remained ahead by 1.31 percentage points.")

    page("Table 1.5  Extraction and prediction costs", "RESULTS")
    entries = [["Descriptor", "VAL ms/image", "TRAIN MiB", "VAL MiB", "CPU family"]]
    entries += [[LABELS[r["feature_set"]], f'{float(r["val_extraction_ms_per_image"]):.2f}',
                 f'{int(r["train_feature_bytes"])/2**20:.2f}', f'{int(r["val_feature_bytes"])/2**20:.2f}',
                 hardware(r["processor"])] for r in extraction]
    tab(entries, [121, 96, 89, 81, 108], 9)
    text("Array sizes are float32 payloads. LBP and GLCM share preprocessing. HOG and pooled HOG share the reported 5.76 ms/image measurement. Timings across hardware and shared operations should not be summed. The retained Swin parameters occupy 105.0 MiB in float32.", "caption")
    entries = [["Input", "E3", "E5", "E9", "E15", "C3", "C5", "C9", "C15"]]
    for name in LABELS:
        rows = {(r["distance"], r["k"]): r for r in classifier if r["feature_set"] == name}
        entries.append([LABELS[name], *(f'{float(rows[d, k]["evaluation_ms_per_image"]):.3f}'
                        for d in ("euclidean", "cosine") for k in ("3", "5", "9", "15"))])
    tab(entries, [103] + [49] * 8, 8.5)
    text("Classifier timings are VAL milliseconds per image, including TRAIN scaling, distances, ranking and votes. E and C denote Euclidean and cosine. Classifier and mRMR ran on AMD family 19h model 50h. Table 1.4 gives selection time per subset. The consolidated CSV records the full CPU strings and timing boundaries.", "caption")
    text("Swin-Tiny has the highest recorded extraction cost per image. For cached inference, the 100-column subset reduces TRAIN payload from 31.96 MiB to 1.12 MiB versus C21 ALL. The subset still requires Swin extraction, so the feature-selection gain applies to downstream storage and comparison.")

    for split in ("val", "test"):
        page(f"{split.upper()} confusion matrices", "FIGURES")
        figure(f"results/member5_final/c21/{split}_knn_confusion.png",
               f"Figure {'6' if split == 'val' else '7'}. Tuned K-NN confusion matrices on {split.upper()}. "
               "The stronger diagonal for Swin-Tiny indicates more correct predictions across breeds. "
               "Panels use their own colour scales. See the confusion CSVs for counts.", 620)

    page("Colour and texture examples", "FIGURES")
    figure("results/color_descriptor/breed_color_histograms.png",
           "Figure 8. RGB and hue distribution examples for different breeds. Similar colours can occur across breeds, limiting classification from colour alone.", 270)
    figure("results/texture/final_C21_examples.png",
           "Figure 9. C21 texture examples with LBP histograms and GLCM statistics. These describe neighbourhood structure and grey-level co-occurrence.", 275)
    page("Gradient examples", "FIGURES")
    figure("results/gradient_descriptor/hog_breed_examples.png",
           "Figure 10. Gradient orientation illustrations for several breeds. They visualise local edge responses. Full HOG also encodes their spatial arrangement.", 610)
    page("SIFT keypoint examples", "FIGURES")
    figure("results/bovw_descriptor/bovw_keypoints.png",
           "Figure 11. SIFT detections and local neighbourhoods on TRAIN examples. The final BoVW histogram counts visual words and discards keypoint location.", 610)

    page("Discussion and contributions")
    text("The frozen backbone performed best on TEST and provides the Milestone 2 comparison point. Raw concatenation was sensitive to recipe and descriptor width. mRMR selected a compact Swin subset and improved over ALL, while the full backbone achieved the highest score. This experiment used one dataset, one frozen backbone and one held-out test split.")
    text("The two handcrafted recipes use different resolutions and filter choices. Their ALL results alone cannot identify which change caused the difference. The original 128 x 128 HOG cache differed on 70 TRAIN and 13 VAL rows from re-extraction. The supplementary final comparison regenerated all baseline feature blocks uniformly before tuning and TEST scoring.")
    tab([["Member", "Individual contribution"],
         ["1", "Shared data handoff, preprocessing, colour features, Table 1.1"],
         ["2", "LBP and GLCM implementations, extraction, texture validation and figures"],
         ["3", "HOG and pooled HOG implementations, C21 extraction and gradient figures"],
         ["4", "Frozen Swin-Tiny, SIFT BoVW, vocabulary study and model figures"],
         ["5", "Feature assembly, NumPy classifiers, tuning, mRMR, scoring and costs"]], [67, 428], 8.8)
    text("The demonstration notebook 07_member5_validation_demo.ipynb reproduces the eight-setting K-NN validation grid for the nine feature sets from the saved caches. Timing sources, split-level scores, confusion counts and column selections are recorded under results/ and features/.")
    text("The companion GUI in milestone_gui/index.html provides a visual walkthrough of preparation, feature extraction, real TEST predictions, classifier settings and costs. Its prediction examples use the fixed classifier and saved feature vectors.")
    text("References and repository evidence", "sub")
    text("Parkhi et al., Cats and Dogs, CVPR 2012 (Oxford-IIIT Pet). Liu et al., Swin Transformer, ICCV 2021. Dalal and Triggs, Histograms of Oriented Gradients for Human Detection, CVPR 2005. Repository evidence includes the descriptor handoffs in docs/, the preprocessing study CSV, and results/member5_final/c21/.")

    doc = SimpleDocTemplate(str(OUT / "CSE480_Milestone_1.pdf"), pagesize=A4,
                            rightMargin=47, leftMargin=47, topMargin=45, bottomMargin=57,
                            title="CSE480 Milestone 1 Pet Breed Classification", author="CSE480 project team")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    build()
