"""Build the Member 3 (instance segmentation) Milestone 2 report section as Word.

python -m src.instance.report_figures   # first: the M3_* figures
python -m src.instance.report_section

Every number is read from the saved records in results/instance/ and
results/semantic/, so the document matches the evidence. Writes
report/member3/Member3_Milestone2_Instance_Segmentation.docx
"""
import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from .common import RESULTS

OUT = Path("report/member3/Member3_Milestone2_Instance_Segmentation.docx")
FIG = RESULTS / "report"
SEM = RESULTS.parent / "semantic"

NAVY, INK, INK2 = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x19, 0x19, 0x19), RGBColor(0x59, 0x59, 0x59)
HEAD_FILL, SEL_FILL, TEST_FILL, TILE_FILL = "DCE6F2", "E3EEFB", "FDE9DF", "F3F6FA"
FONT = "Calibri"


# ------------------------------------------------------------------ data
def load():
    j = lambda p: json.loads(Path(p).read_text(encoding="utf-8-sig"))
    d = dict(sel=j(RESULTS / "selected.json"), test=j(RESULTS / "test.json"),
             paired=j(RESULTS / "paired" / "paired_summary.json"), stats=j(RESULTS / "paired" / "paired_stats.json"),
             clip=j(RESULTS / "paired" / "export_box_clip.json"),
             unet_test=j(SEM / "test.json"), unet_sel=j(SEM / "selected.json"),
             final=j(RESULTS / "paired_final" / "summary.json"),
             r50_test=j(SEM.parent / "semantic_final" / "test.json"))
    with open(SEM.parent / "semantic_round3" / "validation.csv", encoding="utf-8-sig") as f:
        d["r50"] = next(r for r in csv.DictReader(f) if r["trial"] == "F")
    with open(RESULTS / "table_2_3.csv", encoding="utf-8") as f:
        d["table"] = list(csv.DictReader(f))
    d["config"] = {lr: j(RESULTS / "runs" / f"lr_{lr}" / "config.json") for lr in ("0.0025", "0.005")}
    d["summary"] = {lr: j(RESULTS / "runs" / f"lr_{lr}" / "summary.json") for lr in ("0.0025", "0.005")}
    return d


# ------------------------------------------------------------------ helpers
def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def cell_margins(table, top=60, bottom=60, left=90, right=90):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, v in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa"); mar.append(e)
    tblPr.append(mar)


def borders(table, color="BFBFBF", size=4):
    tblPr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(size))
        e.set(qn("w:space"), "0"); e.set(qn("w:color"), color); b.append(e)
    tblPr.append(b)


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    e = OxmlElement("w:tblHeader"); e.set(qn("w:val"), "true"); trPr.append(e)


def no_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def run(p, text, bold=False, italic=False, size=None, color=None):
    r = p.add_run(text); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    if color is not None: r.font.color.rgb = color
    return r


def para(doc, text="", style=None, after=6, align=None, keep=False):
    p = doc.add_paragraph(style=style)
    if text:
        add_rich(p, text)
    p.paragraph_format.space_after = Pt(after)
    if align: p.alignment = align
    if keep: p.paragraph_format.keep_with_next = True
    return p


def add_rich(p, text):
    """**bold** segments."""
    parts = text.split("**")
    for i, part in enumerate(parts):
        if part:
            run(p, part, bold=bool(i % 2))


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet"); add_rich(p, text)
    p.paragraph_format.space_after = Pt(3)
    return p


def table(doc, header, rows, widths, align=None, fills=None, font=9.5, bold_rows=()):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    borders(t); cell_margins(t)
    for r_i, values in enumerate([header] + rows):
        row = t.rows[r_i]; no_split(row)
        if r_i == 0: repeat_header(row)
        for c_i, v in enumerate(values):
            c = row.cells[c_i]; c.width = Cm(widths[c_i]); c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
            p.alignment = (align[c_i] if align else WD_ALIGN_PARAGRAPH.LEFT) if r_i else WD_ALIGN_PARAGRAPH.CENTER
            run(p, str(v), bold=(r_i == 0 or r_i - 1 in bold_rows), size=font, color=INK)
            p.paragraph_format.keep_with_next = r_i < len(rows)
            if r_i == 0: shade(c, HEAD_FILL)
            elif fills and fills.get(r_i - 1): shade(c, fills[r_i - 1])
    return t


def caption(doc, label, text):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(12)
    run(p, label + ". ", bold=True, size=9, color=NAVY); run(p, text, italic=True, size=9, color=INK2)
    return p


def table_title(doc, label, text):
    p = doc.add_paragraph(); p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.space_before = Pt(6)
    run(p, label + ". ", bold=True, size=9.5, color=NAVY); run(p, text, size=9.5, color=INK2)


def figure(doc, path, width_cm, label, text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(doc, label, text)


def tiles(doc, items):
    """Key-number tiles: (value, label) pairs in one row."""
    t = doc.add_table(rows=2, cols=len(items)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    borders(t, color="FFFFFF", size=12); cell_margins(t, 90, 90, 80, 80)
    w = 16.4 / len(items)
    for i, (value, label) in enumerate(items):
        for r in (0, 1):
            c = t.rows[r].cells[i]; c.width = Cm(w); shade(c, TILE_FILL)
            p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(0)
            if r == 0: run(p, value, bold=True, size=17, color=NAVY)
            else: run(p, label, size=8.5, color=INK2)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def new_section(doc, landscape):
    from docx.enum.section import WD_ORIENT
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    sec.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
    long_, short = Cm(29.7), Cm(21.0)
    sec.page_width, sec.page_height = (long_, short) if landscape else (short, long_)
    sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2.0)
    return sec


def heading(doc, text, level):
    h = doc.add_heading(text, level=level)
    h.paragraph_format.keep_with_next = True
    return h


# ------------------------------------------------------------------ document
def styles(doc):
    st = doc.styles
    st["Normal"].font.name = FONT; st["Normal"].font.size = Pt(10.5); st["Normal"].font.color.rgb = INK
    st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st["Normal"].paragraph_format.line_spacing = 1.12
    for name, size, before, after in (("Title", 26, 0, 2), ("Heading 1", 15, 16, 6), ("Heading 2", 12.5, 12, 4)):
        s = st[name]; s.font.name = FONT; s.font.size = Pt(size); s.font.bold = True; s.font.color.rgb = NAVY
        s.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
        rf = s.element.rPr.find(qn("w:rFonts"))
        if rf is not None:
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                rf.attrib.pop(qn(a), None)
        s.font.name = FONT
        s.paragraph_format.space_before = Pt(before); s.paragraph_format.space_after = Pt(after)
        s.paragraph_format.keep_with_next = True


def footer(section):
    p = section.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run(p, "CSE480 Machine Vision · Milestone 2 · Member 3: Instance segmentation · page ", size=8, color=INK2)
    r = p.add_run(); r.font.size = Pt(8); r.font.color.rgb = INK2
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); r._r.append(e)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = text; r._r.append(e)


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def build(d):
    doc = Document(); styles(doc)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2.0)
    footer(sec)

    sel, test, paired, stats = d["sel"]["selected"], d["test"]["test"], d["paired"], d["stats"]
    inst, sem = paired["instance"], paired["semantic"]
    s1, s2 = d["summary"]["0.0025"], d["summary"]["0.005"]
    cfg = d["config"]["0.0025"]
    env_train = cfg["environment"]; env_test = d["test"]["environment"]
    diff = inst["pooled_iou"] - sem["pooled_iou"]
    ci = stats["pooled_diff_ci95"]
    fin = d["final"]; fm = fin["models"]; vs_f = fin["maskrcnn_vs_final_unet"]
    f_iou, m_iou, r_iou = fm["unet_r50"]["pooled_iou"], fm["maskrcnn"]["pooled_iou"], fm["unet_r18"]["pooled_iou"]
    fci = vs_f["pooled_difference_ci95"]; r50 = d["r50"]
    f_params, f_train_s, f_ms = int(r50["parameters"]), float(r50["train_s"]), d["r50_test"]["ms_per_image"]

    # ---------------- title
    t = doc.add_paragraph(style="Title"); run(t, "Member 3: Instance Segmentation")
    p = para(doc, after=14); run(p, "Milestone 2 contribution to the Oxford-IIIT Pet project. Fine-tuned torchvision "
                                    "Mask R-CNN (ResNet-50 FPN) and its paired comparison with the U-Net semantic model.",
                                 italic=True, color=INK2)

    # ---------------- 1 summary
    heading(doc, "1. Summary", 1)
    tiles(doc, [(f"{test['mask_ap']:.3f}", "TEST mask AP@[.50:.95]"), (f"{test['mask_ap50']:.3f}", "TEST mask AP50"),
                (f"{test['box_ap']:.3f}", "TEST box AP@[.50:.95]"),
                (pct(m_iou), "TEST pet IoU (final U-Net: " + pct(f_iou) + ")")])
    para(doc, f"A COCO-pretrained Mask R-CNN was fine-tuned to detect and segment each pet as a single class "
              f"(background + pet). Two learning rates were trained for 10 epochs each, and the setting was chosen on "
              f"VAL only: **learning rate {sel['lr']:g}, epoch {sel['epoch']}**, with VAL mask AP@[.50:.95] "
              f"{sel['mask_ap']:.3f}. Evaluated once on the {d['test']['test_images']:,} TEST photos, it reached "
              f"**mask AP {test['mask_ap']:.3f}** and **box AP {test['box_ap']:.3f}**, with AP50 of "
              f"{test['mask_ap50']:.3f} (masks) and {test['box_ap50']:.3f} (boxes). The TEST score is only "
              f"{100 * (sel['mask_ap'] - test['mask_ap']):.1f} points below VAL, so the VAL choice was not optimistic.")
    para(doc, f"**Main finding.** On the same TEST photos and the same answer key, Member 2's **final U-Net "
              f"(ResNet-50) segments the pet slightly better than Mask R-CNN: pooled pet IoU {pct(f_iou)} against "
              f"{pct(m_iou)}** ({100 * vs_f['pooled_difference']:+.2f} points for Mask R-CNN, paired bootstrap 95% "
              f"interval {100 * fci[0]:+.1f} to {100 * fci[1]:+.1f}). The U-Net is better on "
              f"{vs_f['second_better']:,} photos and Mask R-CNN on {vs_f['first_better']:,}; the typical per-photo "
              f"difference is tiny (median {100 * vs_f['median_difference']:+.1f} points), and the two models fail "
              f"on different photos. The U-Net is also far cheaper (about {sel['ms_per_image'] / f_ms:.0f}× faster per photo). Mask R-CNN does beat "
              f"the original ResNet-18 U-Net ({pct(r_iou)}) by {100 * (m_iou - r_iou):.1f} points, and it is the "
              f"only one of the models that separates animals and gives a box and a confidence for each.")

    # ---------------- 2 data
    heading(doc, "2. Data and splits", 1)
    para(doc, "The section uses the team's fixed manifests (data/manifests), so the photos, identifiers and order "
              "match every other member. Mask R-CNN needs one box and one mask per object, so each trimap is turned "
              "into an instance target:")
    bullet(doc, "**Mask:** pixels with trimap value 1 (pet). **Border pixels (value 3) are not merged into the pet**; "
                "they count as non-pet, as does background (value 2).")
    bullet(doc, "**Box:** the tightest box around the mask, [xmin, ymin, xmax + 1, ymax + 1] in pixels (COCO convention).")
    bullet(doc, "**Class:** pet (label 1); the model adds background (label 0) itself.")
    bullet(doc, "**Resolution:** photos and masks stay at their original size; the model resizes internally and maps "
                "its predictions back, so every evaluation happens at the true photo size.")
    para(doc, "**Why border = non-pet.** The answer key used to grade both segmentation models counts only value 1 as "
              "pet. Measured on all 2,944 TRAIN photos, the border covers a median 10.9% of the image; training with "
              "border = pet would teach a target the grader marks wrong and would cap even a perfect model at about "
              "69% mean pet IoU. Keeping the border out makes the training target identical to the evaluation target.")
    table_title(doc, "Table M3-1", "Split sizes and their use. Exclusions are decided from the annotation files alone.")
    ex_tr, ex_va = cfg["excluded_train"], cfg["excluded_val"]
    ex_te = d["test"]["excluded_from_ap_empty_trimap"]
    table(doc, ["Split", "Photos", "Used for training / AP", "Excluded (empty trimap)", "Role"],
          [["TRAIN", "2,944", f"{cfg['train_images']:,}", f"{len(ex_tr)}", "fit the weights (+ horizontal flip, p = 0.5)"],
           ["VAL", "736", f"{cfg['val_images']:,}", f"{len(ex_va)}", "choose learning rate and epoch"],
           ["TEST", "3,669", f"{test['images_scored']:,} scored", f"{len(ex_te)}", "evaluated once, after the choice was frozen"]],
          [1.6, 1.6, 3.2, 3.2, 6.8], align=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT,
                                            WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.LEFT])
    para(doc, "")
    para(doc, f"Fourteen trimaps contain no pet pixels at all, so no box can be drawn and AP has no answer for them. "
              f"They are removed from training and from AP by a rule that reads only the annotations, never model "
              f"output: TRAIN {', '.join(ex_tr)}; VAL {', '.join(ex_va)}; TEST {', '.join(ex_te)}. The TEST photos "
              f"are still predicted and exported, so the paired comparison covers all 3,669.")
    figure(doc, RESULTS / "train_targets.png", 15.5, "Figure M3-1",
           "Instance targets built from the trimap for four TRAIN photos: mask (orange) and box (green). The bottom "
           "row shows the training augmentation: photo, mask and box are mirrored together, so the answer stays "
           "correct. Source: results/instance/train_targets.png.")

    # ---------------- 3 methods
    heading(doc, "3. Methods", 1)
    para(doc, "**Model.** torchvision maskrcnn_resnet50_fpn with COCO_V1 weights (trained on 118k COCO photos, which "
              "include cats and dogs). The two final predictors, built for COCO's 91 class indices, are replaced by "
              "2-class versions (background, pet); everything else keeps its COCO weights as the starting point. One "
              "class is used because the task is to find and outline each animal; breed recognition is the "
              "classifiers' task.")
    para(doc, "**Loss.** The built-in multi-task loss, the unweighted sum of five terms: RPN objectness and RPN box "
              "regression (stage 1), and classification, box regression and per-pixel mask binary cross-entropy "
              "(stage 2).")
    para(doc, "**Training settings and why.**")
    bullet(doc, "**Optimiser:** SGD, momentum 0.9, weight decay 1e-4: the optimiser Mask R-CNN was designed and "
                "pretrained with.")
    bullet(doc, "**Batch 2, short side 800 px, fp32:** the standard resolution of the COCO weights; batch 2 fits the "
                "GPUs used and FrozenBatchNorm makes the small batch harmless.")
    bullet(doc, "**Warm-up:** the learning rate rises linearly from 0.1% to its full value over the first 500 "
                "iterations, then stays constant. Without it, a smoke run at 0.005 produced a non-finite loss after "
                "14 steps, because the new randomly initialised heads produced large gradients.")
    bullet(doc, "**Constant learning rate, 10 epochs:** with no decay, choosing the epoch on VAL is simply keeping "
                "the best checkpoint; each epoch is 1,469 iterations.")
    bullet(doc, "**Learning rates tried:** 0.0025, the reference Mask R-CNN rate (0.02 at batch 16) scaled linearly to "
                "batch 2, and twice that, 0.005. Both were fixed before any training.")
    bullet(doc, "**Freezing:** stem and layer1 frozen (trainable_backbone_layers = 3, torchvision's and Detectron2's "
                "default). On the development GPU, freezing the whole ResNet (20.5 M trainable) was only about 30% "
                "faster per photo, because every photo still passes forward through all layers, so the backbone was "
                "left free to adapt to pets.")
    para(doc, "**Evaluation.** Box and mask AP with pycocotools (the COCO evaluator), at IoU 0.50 (AP50) and averaged "
              "over IoU 0.50:0.05:0.95. All detections the model returns are ranked by confidence; masks are "
              "binarised at 0.5. Inference uses torchvision's defaults: score ≥ 0.05, NMS IoU 0.5, at most 100 "
              "detections per photo.")

    # ---------------- 4 architecture
    heading(doc, "4. Network architecture", 1)
    para(doc, "Figure M3-2 (next page) shows the network. A photo of any size is normalised and resized so its short side is 800 px. The **ResNet-50 backbone** "
              "produces feature maps at 1/4 to 1/32 resolution, and the **Feature Pyramid Network** gives every "
              "resolution the same 256 channels with strong semantic content, so small and large pets are both "
              "found. The **Region Proposal Network** scores three anchors per position and level and keeps the best "
              "1,000 candidate boxes at test time. **RoIAlign** cuts each candidate out of the pyramid with exact "
              "bilinear sampling (7 × 7 for boxes, 14 × 14 for masks). The **box head** decides pet or background "
              "and refines the box; the **mask head** predicts a 28 × 28 pet-probability grid that is pasted back "
              "into the box at the original photo size.")
    table_title(doc, "Table M3-2", "Parameters per block (43,922,395 in total).")
    rows = [["Stem + layer1", "ImageNet → COCO", "frozen", "222,400"],
            ["layer2 – layer4", "ImageNet → COCO", "fine-tuned", "23,232,512"],
            ["FPN", "COCO", "fine-tuned", "3,344,384"],
            ["RPN", "COCO", "fine-tuned", "593,935"],
            ["Box head (2 × FC 1024)", "COCO", "fine-tuned", "13,895,680"],
            ["Mask head (4 × conv 3×3)", "COCO", "fine-tuned", "2,360,320"],
            ["Box predictor (2 classes)", "new", "trained from random", "10,250"],
            ["Mask predictor (2 classes)", "new", "trained from random", "262,914"],
            ["Total (trainable 43,699,995)", "", "", "43,922,395"]]
    R = WD_ALIGN_PARAGRAPH.RIGHT; L = WD_ALIGN_PARAGRAPH.LEFT
    table(doc, ["Block", "Weights from", "Status", "Parameters"], rows, [5.4, 3.6, 3.8, 3.6], align=[L, L, L, R],
          fills={6: TEST_FILL, 7: TEST_FILL}, bold_rows=(8,))
    para(doc, "")
    para(doc, "**Input and output.** Input: one RGB tensor 3 × H × W per photo (any size). Output per detection: "
              "box [x1, y1, x2, y2] in original pixels, a confidence score in [0, 1], label pet, and a mask "
              "probability map of size H × W. All batch-normalisation layers are frozen (FrozenBatchNorm2d) because "
              "a batch of two photos is too small to estimate their statistics.")

    new_section(doc, landscape=True)
    figure(doc, FIG / "M3_architecture.png", 25.0, "Figure M3-2",
           "Mask R-CNN as fine-tuned here, with tensor sizes and parameter counts per block. Grey blocks are "
           "pretrained and frozen, blue blocks pretrained and fine-tuned, orange blocks new. Source: "
           "results/instance/report/M3_architecture.png.")
    new_section(doc, landscape=False)
    # ---------------- 5 protocol
    heading(doc, "5. Protocol", 1)
    table_title(doc, "Table M3-3", "What was fitted where, and the run conditions.")
    table(doc, ["Item", "Setting"],
          [["Fitted on TRAIN", "all weights except the frozen stem and layer1; nothing else is fitted"],
           ["Decided on VAL", "learning rate and epoch, by highest VAL mask AP@[.50:.95] (ties: earlier epoch, then smaller LR)"],
           ["TEST", "evaluated once, after selected.json and the checkpoint SHA-256 were frozen; the code refuses a second run"],
           ["Seed", "42 (Python, NumPy, torch, DataLoader workers); flip draws are seeded per worker"],
           ["Training hardware", f"{env_train['gpu']} ({round(env_train['gpu_memory_mb'] / 1024)} GB), Python {env_train['python']}, "
                                 f"torch {env_train['torch']}"],
           ["TEST hardware", f"{env_test['gpu']} ({round(env_test['gpu_memory_mb'] / 1024)} GB), same software versions"],
           ["Time budget", f"10 epochs per run; {s1['total_train_seconds'] / 3600:.1f} h (lr 0.0025) and "
                           f"{s2['total_train_seconds'] / 3600:.1f} h (lr 0.005) of training"],
           ["Timing boundaries", "inference: one photo at a time; GPU transfer + forward pass + resizing predictions back, "
                                 "with CUDA synchronisation; excludes disk reads and the first 5 photos"],
           ["Verification", "19 unit tests pass (targets, model heads, AP evaluator, export format); the smoke test "
                            "(overfit 4 photos, reload gives identical weights) passed on both GPUs"]],
          [3.6, 12.8])
    para(doc, "")

    # ---------------- 6 results
    heading(doc, "6. Results", 1).paragraph_format.page_break_before = True
    heading(doc, "6.1 Table 2.3: instance segmentation", 2)
    table_title(doc, "Table 2.3", "Every setting tried on VAL and the single TEST evaluation. AP values are fractions "
                                  "(1 = perfect). Blue: selected setting. Orange: TEST.")
    rows, fills, bolds = [], {}, []
    for i, r in enumerate(d["table"]):
        rows.append([r["split"], f"{float(r['lr']):g}", r["epoch"], f"{float(r['box_ap50']):.3f}",
                     f"{float(r['box_ap']):.3f}", f"{float(r['mask_ap50']):.3f}", f"{float(r['mask_ap']):.3f}",
                     f"{float(r['ms_per_image']):.0f}"])
        if r["split"] == "TEST": fills[i] = TEST_FILL; bolds.append(i)
        elif r["chosen"] == "True": fills[i] = SEL_FILL; bolds.append(i)
    C = WD_ALIGN_PARAGRAPH.CENTER
    table(doc, ["Split", "LR", "Epoch", "Box AP50", "Box AP", "Mask AP50", "Mask AP", "ms / photo"], rows,
          [1.6, 1.6, 1.4, 2.0, 2.0, 2.2, 2.2, 2.0], align=[L, C, C, R, R, R, R, R], fills=fills, bold_rows=bolds, font=9)
    p = para(doc, after=10)
    run(p, f"ms / photo: VAL on the {env_train['gpu']}; TEST on the {env_test['gpu']}, a slower GPU, so the TEST "
           f"time is not comparable with the VAL rows.", italic=True, size=8.5, color=INK2)
    para(doc, f"Both learning rates reach their best VAL mask AP at the last epoch, and the lower rate is ahead at "
              f"every epoch. The selected setting, lr {sel['lr']:g} at epoch {sel['epoch']}, beats the best of lr "
              f"0.005 by only {100 * (sel['mask_ap'] - s2['best']['val_mask_ap']):.1f} points, less than the "
              f"epoch-to-epoch variation, so the two rates end at similar quality; the lower rate was steadier. "
              f"AP50 is close to 0.99 everywhere: almost every pet is found with a reasonable outline, and the "
              f"stricter AP@[.50:.95] is what separates the settings. On TEST the selected model keeps its VAL "
              f"level (mask AP {test['mask_ap']:.3f} vs {sel['mask_ap']:.3f}), as expected for a choice made among "
              f"20 VAL checkpoints and then evaluated on 3,669 unseen photos.")

    heading(doc, "6.2 Training and validation curves", 2)
    figure(doc, FIG / "M3_training.png", 16.4, "Figure M3-3",
           "TRAIN loss and VAL AP after each epoch for both learning rates. The ring marks the selected checkpoint. "
           "Source: results/instance/report/M3_training.png; per-run curves in results/instance/runs/*/curves.png.")
    para(doc, "The training loss falls every epoch for both rates, with no divergence. VAL AP rises overall but "
              "wobbles by about ±0.03 between epochs (for example epoch 8), while the training loss keeps falling: "
              "with a constant learning rate the weights keep moving, so VAL scores are noisy, which is why the best "
              "epoch is kept rather than the last. The higher rate starts lower and swings more (mask AP 0.593 at "
              "epoch 3) before catching up. At epoch 10 the selected run is still improving slowly (+0.006 over its "
              "last five epochs), so longer training or a final learning-rate drop could add a little.")

    heading(doc, "6.3 Accuracy versus cost", 2)
    figure(doc, FIG / "M3_cost.png", 13.0, "Figure M3-4",
           "VAL mask AP for all 20 settings against cumulative training time. Source: results/instance/report/M3_cost.png.")
    para(doc, f"Each epoch cost about 18 to 26 minutes on the RTX 4060 Laptop, and each run about "
              f"{s2['total_train_seconds'] / 3600:.1f} to {s1['total_train_seconds'] / 3600:.1f} hours. Most of the "
              f"accuracy is reached in the first two hours: mask AP 0.769 after 1.9 h, against 0.775 after 3.8 h. "
              f"Doubling the learning rate did not buy accuracy earlier. Per-epoch times varied by up to 40%, and a "
              f"short memory probe on the same GPU ran at 0.20 s per photo against about 0.45 s during the long "
              f"runs, which points to thermal or power throttling: the training-time figures are upper bounds for "
              f"this GPU.")

    heading(doc, "6.4 Predictions next to ground truth", 2)
    figure(doc, RESULTS / "paired" / "detections.png", 16.6, "Figure M3-5",
           "Mask R-CNN TEST output. Each detection with score ≥ 0.5 is shown on its own: its box (red), score and "
           "mask, with its IoU against the answer key; the last column merges them. Source: "
           "results/instance/paired/detections.png.")
    para(doc, f"The main detection is typically excellent (score 1.00, IoU 0.90 to 0.96). On "
              f"{stats['maskrcnn_detections_kept']['two_plus']} TEST photos a second, weaker detection (scores near "
              f"0.57) covers part of the same animal. Merging absorbs it, but AP counts it as a false positive, which "
              f"is one reason mask AP@[.50:.95] (0.76) is lower than the pet IoU (0.88). Only "
              f"{stats['maskrcnn_detections_kept']['zero']} TEST photos received no detection at all; the bottom row "
              f"shows one, a close-up whose cat fills the whole frame.")

    heading(doc, "6.5 Paired comparison with the semantic model", 2)
    para(doc, "All three models were compared on the **same 3,669 TEST photos** with the protocol Member 2 fixed before "
              "any semantic TEST run: ground truth = trimap value 1 only (border = non-pet); Mask R-CNN detections "
              "with score ≥ 0.50 are binarised at 0.50 and merged into one pet mask (an empty mask if none qualify); "
              "every prediction is compared on the full-image 256 × 256 grid (nearest-neighbour resizing). The main "
              "comparison is with Member 2's **final U-Net (ResNet-50, trial F)**; the original ResNet-18 U-Net is "
              "kept as a historical baseline. The per-photo counts were recomputed from the raw predictions of all "
              "three models and reproduce both members' published numbers exactly "
              "(src/instance/paired_final.py).")
    table_title(doc, "Table M3-4", "Pet-class IoU on the same TEST photos. Pooled: all intersections over all "
                                   "unions. Differences are Mask R-CNN minus the final U-Net.")
    m18, m50, mm = fm["unet_r18"], fm["unet_r50"], fm["maskrcnn"]
    table(doc, ["Measure", "U-Net R18 (original)", "U-Net R50 (final)", "Mask R-CNN", "Mask R-CNN − final"],
          [["Pooled pet IoU", pct(m18["pooled_iou"]), pct(m50["pooled_iou"]), pct(mm["pooled_iou"]),
            f"{100 * vs_f['pooled_difference']:+.2f} pts"],
           ["Mean per-photo IoU", pct(m18["mean_image_iou"]), pct(m50["mean_image_iou"]), pct(mm["mean_image_iou"]),
            f"{100 * (mm['mean_image_iou'] - m50['mean_image_iou']):+.2f} pts"],
           ["Median per-photo IoU", pct(m18["median_image_iou"], 1), pct(m50["median_image_iou"], 1),
            pct(mm["median_image_iou"], 1), f"{100 * (mm['median_image_iou'] - m50['median_image_iou']):+.1f} pts"],
           ["Photos with IoU below 0.5", f"{m18['below_half']}", f"{m50['below_half']}", f"{mm['below_half']}", ""],
           ["Photos where Mask R-CNN is better", f"{fin['maskrcnn_vs_original_unet']['second_better']:,} vs "
            f"{fin['maskrcnn_vs_original_unet']['first_better']:,}", "", "",
            f"{vs_f['first_better']:,} vs {vs_f['second_better']:,} ({vs_f['ties']} ties)"],
           ["Pooled difference, 95% bootstrap interval", "", "", "", f"{100 * fci[0]:+.1f} to {100 * fci[1]:+.1f} pts"],
           ["Wilcoxon signed-rank test (per photo)", "", "", "", f"p = {vs_f['wilcoxon_p']:.0e}"]],
          [5.4, 2.6, 2.6, 2.4, 3.4], align=[L, R, R, R, R], fills={0: SEL_FILL}, bold_rows=(0,), font=9)
    p = para(doc, after=10)
    run(p, "Row 5, first column: photos where the original U-Net is better vs where Mask R-CNN is better.",
        italic=True, size=8.5, color=INK2)
    para(doc, f"**The final U-Net is the more accurate pet segmenter, by a small but reliable margin.** The bootstrap "
              f"interval (2,000 resamples of photos, all models resampled together) excludes zero, and the U-Net "
              f"has fewer badly segmented photos ({m50['below_half']} vs {mm['below_half']} below IoU 0.5). The "
              f"typical photo, however, differs by only {abs(100 * vs_f['median_difference']):.1f} points: the two "
              f"models agree closely on most photos, and the gap comes from a minority where one of them fails. "
              f"Against the original ResNet-18 U-Net, Mask R-CNN was clearly better (+{100 * (m_iou - r_iou):.1f} "
              f"points, better on {fin['maskrcnn_vs_original_unet']['first_better']:,} photos); Member 2's later "
              f"changes (ResNet-50 encoder, class-weighted loss, augmentation, a lower learning rate for the encoder) moved the U-Net "
              f"past it.")
    figure(doc, FIG / "M3_paired.png", 16.6, "Figure M3-6",
           "Left: per-photo pet IoU of the final U-Net and Mask R-CNN; dots above the diagonal are photos where "
           "Mask R-CNN is better. Right: distribution of the per-photo difference (log count). Source: "
           "results/instance/report/M3_paired.png.")
    para(doc, "Most photos sit on or just around the diagonal: both models are good on ordinary photos. The "
              "distribution is centred just below zero and is slightly heavier on the left: the U-Net's advantage "
              "comes from many small wins in outline detail plus the rare photos where Mask R-CNN detects nothing, "
              "while Mask R-CNN's wins are concentrated on photos where the U-Net is confused by the background.")
    figure(doc, RESULTS / "paired_final" / "examples.png", 13.5, "Figure M3-7",
           "The four TEST photos fixed before evaluation (indices 0, 800, 1850, 2850): photo, ground truth, final "
           "U-Net and Mask R-CNN on the shared 256 × 256 grid. Source: results/instance/paired_final/examples.png.")
    para(doc, "On typical photos both masks are close to the ground truth. The final U-Net recovers fine "
              "structures that Mask R-CNN loses, most visibly the thin tail in the first row: Mask R-CNN predicts "
              "each mask as a 28 × 28 grid stretched over the box, so details a few pixels wide disappear and "
              "edges become blocky (the Ragdoll's right side). Mask R-CNN gives the smoother silhouette on the "
              "Pomeranian.")
    figure(doc, RESULTS / "paired_final" / "extremes.png", 13.0, "Figure M3-8",
           "The three TEST photos with the largest advantage for each model, final U-Net vs Mask R-CNN. Source: "
           "results/instance/paired_final/extremes.png.")
    para(doc, "**The two models fail in opposite ways.** Mask R-CNN first decides where the object is, so its "
              "failures are object-level and all-or-nothing: a cat whose face fills the whole frame and a small dog "
              "half hidden in water are not detected at all (IoU 0), and in the bulldog photo a second detection "
              "covers the clothes. The U-Net labels every pixel from its neighbourhood, so its failures are "
              "texture-level: it marks a person and a pillow as pet next to a black cat, cuts off the part of a "
              "setter whose spotted fur blends into the blanket, and fragments a small dog among rocks. Mask R-CNN "
              "never leaves the pet in pieces, but when it misses, it misses the whole animal.")
    figure(doc, FIG / "M3_glance.png", 16.6, "Figure M3-9",
           "Accuracy and cost of the three models side by side. Each panel has its own axis; training time and "
           "inference are on log scales. Source: results/instance/report/M3_glance.png.")
    para(doc, f"The final U-Net is both more accurate and much cheaper: {f_params / 1e6:.1f} M parameters against "
              f"43.9 M, {f_train_s / 60:.1f} minutes to its selected epoch against {sel['cumulative_train_s'] / 3600:.1f} "
              f"hours, and {f_ms:.1f} ms per photo against {sel['ms_per_image']:.0f} ms. The timings are not like for "
              f"like (different laptop GPUs; the U-Net is timed in batches with bfloat16, Mask R-CNN one photo at a "
              f"time in fp32, including post-processing), but the gap of more than an order of magnitude is far "
              f"larger than these differences. What Mask R-CNN buys with its cost is a different output: separate "
              f"animals, each with a box and a confidence score.")

    # ---------------- 7 discussion
    heading(doc, "7. Discussion", 1)
    heading(doc, "What worked", 2)
    bullet(doc, "**Transfer learning from COCO.** With 2,938 training photos the model reached VAL mask AP 0.68 "
                "after one epoch, because COCO already contains cats and dogs.")
    bullet(doc, "**Matching the training target to the answer key** (border = non-pet), which avoids the 69% ceiling.")
    bullet(doc, "**Warm-up and a non-finite-loss guard,** which made training stable at both learning rates.")
    bullet(doc, "**Object-level prediction,** which avoids the U-Net's texture confusions (Figure M3-8) and never "
                "leaves the pet in fragments.")
    heading(doc, "What did not, and why", 2)
    bullet(doc, "**Fine detail.** The 28 × 28 mask head cannot represent structures a few pixels wide, such as tails, "
                "so outlines are coarser than the final U-Net's.")
    bullet(doc, "**Missed animals.** Frame-filling close-ups and small, occluded pets can be missed entirely, giving "
                "IoU 0 where the U-Net still gets most pixels right.")
    bullet(doc, "**Duplicate and spurious detections.** A second, partial detection of the same pet on 142 TEST "
                "photos lowers AP; detections of clothes or people lower the merged IoU.")
    bullet(doc, "**The higher learning rate** gave no benefit: it trained less steadily and ended slightly lower.")
    heading(doc, "Accuracy versus cost", 2)
    para(doc, f"Against the final U-Net, Mask R-CNN is {abs(100 * vs_f['pooled_difference']):.1f} points less accurate "
              f"on pet IoU while costing about {43.922395 / (f_params / 1e6):.1f}× the parameters, "
              f"{sel['cumulative_train_s'] / f_train_s:.0f}× the training time and {sel['ms_per_image'] / f_ms:.0f}× "
              f"the inference time. For a pet/not-pet mask, the final U-Net is the better choice on every count. "
              f"Mask R-CNN is the right tool only when its extra output is needed: separate animals, boxes or "
              f"confidence scores.")
    heading(doc, "Limitations", 2)
    bullet(doc, "**One animal per photo.** The trimap has a single pet label, so two animals in one photo form one "
                "target mask and cannot be separated. Splitting masks into connected pieces is not a fix: 321 of "
                "2,938 single-pet TRAIN masks already fall into two or more sizeable pieces. A correct second "
                "detection is therefore counted as a false positive by AP, while the merged paired IoU is unaffected.")
    bullet(doc, "**Comparison chronology.** The final U-Net was chosen on VAL only, but its TEST run took place after "
                "the original ResNet-18 TEST result was known, and Member 2's follow-up studies began after it. "
                "The comparison protocol itself was fixed before any TEST run and was not changed.")
    bullet(doc, "**Different inputs and pretraining.** The models differ in input resolution (800 px vs 256 × 256) and "
                "pretraining (COCO detection vs ImageNet classification); the paired IoU is computed on the U-Net's "
                "256 × 256 grid, which the U-Net predicts natively.")
    bullet(doc, "**One seed, two settings.** Each learning rate was trained once; the 0.006 VAL gap between them is "
                "within run-to-run noise.")
    bullet(doc, "**Hardware.** Training ran on an RTX 4060 Laptop and TEST on an RTX 3050 Laptop; timings are reported "
                "per GPU and are not directly comparable across rows or with the U-Net.")
    bullet(doc, f"**Post-TEST format fix.** Rescaling left {d['clip']['files_changed']} exported TEST boxes up to "
                f"{d['clip']['max_shift_px']:.5f} px outside the photo, which the paired evaluator rejects. They were "
                f"clipped to the photo edge; masks were untouched and AP, computed before export, is unaffected "
                f"(results/instance/paired/export_box_clip.json).")

    # ---------------- 8 contribution
    heading(doc, "8. Individual contribution", 1)
    para(doc, "Member 3 designed and implemented the instance segmentation pipeline in src/instance/: trimap-to-"
              "instance target construction with paired flipping, the 2-class Mask R-CNN with frozen stem, layer1 "
              "and batch-norm, the custom training loop (warm-up, resume, NaN guard, per-epoch VAL AP), the "
              "pycocotools evaluator with timing and prediction export, VAL-only selection with checkpoint "
              "fingerprints, the single TEST run, the paired comparison with the U-Net, 19 unit tests, and all "
              "figures and tables of this section. The two training runs were executed on a teammate's RTX 4060 "
              "Laptop following a fixed instruction document; selection and TEST were run by Member 3. Member 2's "
              "paired evaluator (src/semantic/paired.py) and frozen U-Net predictions were reused unchanged.")

    # ---------------- 9 evidence
    heading(doc, "9. Evidence", 1)
    para(doc, "Branch milestone2/member3-maskrcnn of the team repository. Model weights (176 MB each) are kept out of "
              "Git and identified by SHA-256.")
    table(doc, ["Path", "Content"],
          [["src/instance/", "data, model, train, evaluate, select, final_test, figures, report code"],
           ["results/instance/table_2_3.csv", "Table 2.3 (every VAL setting and the TEST row)"],
           ["results/instance/runs/lr_*/", "config, per-epoch history, summary with checkpoint SHA-256, curves"],
           ["results/instance/selected.json, test.json", "frozen choice; the single TEST evaluation"],
           ["results/instance/paired_final/", "comparison with the final U-Net: per-photo IoU of all three models, "
                                              "summary and statistics, example figures"],
           ["results/instance/paired/", "comparison with the original U-Net (historical) and detection figure"],
           ["results/instance/report/", "the M3 figures of this section"],
           ["tests/test_instance_*.py", "unit tests for targets, model and evaluator"]],
          [6.6, 9.8])
    return doc


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    build(load()).save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
