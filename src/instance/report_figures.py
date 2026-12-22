"""Report figures for the Member 3 section (no network is run).

python -m src.instance.report_figures

Reads the saved run histories, selection, TEST and paired-comparison records and
writes publication figures to results/instance/report/:
  M3_architecture.png   block diagram with sizes, parameters, frozen/fine-tuned/new
  M3_training.png       TRAIN loss and VAL AP per epoch for both runs
  M3_cost.png           VAL mask AP against cumulative training time, every setting
  M3_paired.png         per-image pet IoU, U-Net vs Mask R-CNN, on the same TEST photos
  M3_glance.png         accuracy and cost side by side (small multiples)
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np

from .common import RESULTS

OUT = RESULTS / "report"
SEMANTIC = RESULTS.parent / "semantic"

# Palette (validated reference instance): slot 1 blue, slot 2 orange; neutrals for text/grid.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8c8c8c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TINT = {"frozen": ("#efefef", "#8c8c8c"), "tuned": ("#dceafb", BLUE), "new": ("#fde3d6", ORANGE),
        "op": ("#ffffff", "#c2c2c2")}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 12, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 12.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 10, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200,
})


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def runs():
    out = {}
    for d in sorted((RESULTS / "runs").iterdir()):
        if (d / "summary.json").exists() and not d.name.endswith("_smoke"):
            s = json.loads((d / "summary.json").read_text())
            out[s["lr"]] = [{k: float(v) for k, v in r.items() if k != "best_so_far"}
                            for r in read_csv(d / "history.csv")]
    return out


def style_for(lr, chosen_lr):
    return (BLUE, 2.2, 3) if lr == chosen_lr else (GREY, 1.6, 2)


# ---------------------------------------------------------------- architecture
def box(ax, x, y, w, h, title, lines=(), kind="op", fs=10.6):
    face, edge = TINT[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=face, ec=edge, lw=1.4 if kind != "op" else 1.0))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=fs, fontweight="bold")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.52 - 0.27 * i, line, ha="center", va="top", fontsize=fs - 1.6, color=INK2)


def arrow(ax, p, q, color=INK2, style="-|>", lw=1.1, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def architecture():
    fig, ax = plt.subplots(figsize=(17, 8.2))
    ax.set_xlim(0, 23); ax.set_ylim(0, 10.6); ax.axis("off")
    ax.set_title("Mask R-CNN ResNet-50 FPN as fine-tuned here (torchvision, COCO_V1 weights)", fontsize=16)

    box(ax, 0.2, 6.6, 2.4, 1.6, "Input photo", ["3 × H × W, any size", "e.g. 3 × 375 × 500"], "op")
    box(ax, 0.2, 4.2, 2.4, 1.9, "Transform", ["ImageNet normalise", "short side → 800", "long side ≤ 1333", "0 parameters"], "op")
    arrow(ax, (1.4, 6.6), (1.4, 6.1))

    stages = [("Stem  conv7×7 + pool", "64 ch, 1/4", "9.4 K", "frozen"),
              ("layer1  (3 blocks)", "C2: 256 ch, 1/4", "0.21 M", "frozen"),
              ("layer2  (4 blocks)", "C3: 512 ch, 1/8", "1.21 M", "tuned"),
              ("layer3  (6 blocks)", "C4: 1024 ch, 1/16", "7.08 M", "tuned"),
              ("layer4  (3 blocks)", "C5: 2048 ch, 1/32", "14.94 M", "tuned")]
    ax.text(4.75, 9.75, "ResNet-50 backbone", ha="center", fontsize=13, fontweight="bold")
    ys = [8.25, 6.75, 5.25, 3.75, 2.25]
    for (name, size, params, kind), y in zip(stages, ys):
        box(ax, 3.3, y, 2.9, 1.15, name, [f"{size} · {params}"], kind, fs=10.4)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        arrow(ax, (4.75, y0), (4.75, y1 + 1.15))
    arrow(ax, (2.6, 5.15), (3.3, 8.8), rad=-0.2)
    ax.text(3.3, 1.95, "FrozenBatchNorm in every block\n(a batch of 2 photos is too\nsmall for BN statistics)",
            ha="left", va="top", fontsize=10, color=INK2, style="italic")

    ax.text(7.95, 9.75, "FPN  ·  3.34 M", ha="center", fontsize=13, fontweight="bold")
    fy = [6.75, 5.25, 3.75, 2.25]
    for name, y, src in zip(["P2  1/4", "P3  1/8", "P4  1/16", "P5  1/32"], fy, ys[1:]):
        box(ax, 7.0, y, 1.9, 1.15, name, ["256 ch"], "tuned", fs=11)
        arrow(ax, (6.2, src + 0.57), (7.0, y + 0.57))
    box(ax, 7.0, 0.55, 1.9, 1.15, "P6  1/64", ["max-pool of P5"], "tuned", fs=11)
    arrow(ax, (7.95, 2.25), (7.95, 1.7))
    for y0, y1 in zip(fy[1:], fy[:-1]):
        arrow(ax, (8.6, y0 + 1.15), (8.6, y1), color=BLUE, lw=0.9)
    ax.text(7.95, 9.3, "256 ch at every level", ha="center", va="top", fontsize=10, color=INK2)
    ax.text(7.95, 8.95, "lateral 1×1 conv +\ntop-down upsample + add (↑)", ha="center", va="top", fontsize=9.6, color=BLUE)
    ax.text(7.95, 8.35, "shared by RPN and RoIAlign", ha="center", va="top", fontsize=10, color=INK2)

    box(ax, 10.1, 6.9, 3.2, 2.2, "RPN  ·  0.59 M", ["3×3 conv + 2 small heads", "3 anchors / position / level",
                                                    "sizes 32–512, ratios 0.5/1/2", "→ 2000 (train) / 1000 (test)",
                                                    "proposals after NMS 0.7"], "tuned")
    box(ax, 10.1, 3.6, 3.2, 2.4, "RoIAlign  ·  0 params", ["crop each proposal from", "P2–P5 with exact (bilinear)",
                                                          "sampling, no rounding", "box branch: 7 × 7 × 256",
                                                          "mask branch: 14 × 14 × 256"], "op")
    arrow(ax, (8.9, 6.0), (10.1, 7.6), rad=-0.15)
    arrow(ax, (8.9, 4.3), (10.1, 4.8))
    arrow(ax, (11.7, 6.9), (11.7, 6.0))
    ax.text(11.85, 6.42, "proposals", fontsize=10, color=INK2)

    box(ax, 14.1, 6.7, 2.7, 2.2, "Box head  ·  13.90 M", ["flatten 7·7·256", "FC 1024 → FC 1024", "(pretrained, fine-tuned)"], "tuned")
    box(ax, 17.2, 7.3, 2.6, 1.6, "Box predictor", ["class: 2 logits", "box: 2 × 4 deltas", "10,250 params (NEW)"], "new")
    box(ax, 14.1, 2.6, 2.7, 2.4, "Mask head  ·  2.36 M", ["4 × conv3×3, 256 ch", "on 14 × 14", "(pretrained, fine-tuned)"], "tuned")
    box(ax, 17.2, 2.9, 2.6, 1.8, "Mask predictor", ["deconv → 28 × 28", "1×1 conv: 2 masks", "262,914 params (NEW)"], "new")
    arrow(ax, (13.3, 5.2), (14.1, 7.4), rad=-0.15)
    arrow(ax, (13.3, 4.4), (14.1, 3.8))
    arrow(ax, (16.8, 7.8), (17.2, 8.1))
    arrow(ax, (16.8, 3.8), (17.2, 3.8))

    box(ax, 20.3, 3.3, 2.6, 4.6, "Output per pet", ["(original photo size)", "", "box [x1, y1, x2, y2]", "score in [0, 1]",
        "label = pet", "mask: 28 × 28 pasted", "into the box; ≥ 0.5 = pet", "", "kept: score ≥ 0.05,", "NMS IoU 0.5,", "≤ 100 per photo"], "op", fs=10.6)
    arrow(ax, (19.8, 8.1), (20.3, 7.2))
    arrow(ax, (19.8, 3.8), (20.3, 4.3))

    handles = [Patch(fc=TINT[k][0], ec=TINT[k][1], label=l) for k, l in
               [("frozen", "pretrained, frozen (222,400 params)"), ("tuned", "pretrained, fine-tuned"),
                ("new", "new, randomly initialised (273,164)"), ("op", "no learned parameters")]]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(10.0 / 23, 0.0), ncol=1, fontsize=11,
              handlelength=1.6, handleheight=1.1, title="Weights", title_fontsize=12)
    ax.text(0.2, 10.3, "Total 43,922,395 parameters  ·  trainable 43,699,995  ·  classes: background + pet",
            fontsize=12, color=INK2)
    fig.savefig(OUT / "M3_architecture.png", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- training curves
def training(hist, chosen):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    panels = [("total_loss", "TRAIN total loss", None),
              ("val_mask_ap", "VAL mask AP@[.50:.95] (selection)", (0.55, 0.80)),
              ("val_box_ap", "VAL box AP@[.50:.95]", (0.60, 0.85))]
    for ax, (key, title, ylim) in zip(axes, panels):
        for lr, h in sorted(hist.items(), reverse=True):
            color, lw, z = style_for(lr, chosen["lr"])
            ep = [r["epoch"] for r in h]
            ax.plot(ep, [r[key] for r in h], color=color, lw=lw, marker="o", ms=5, zorder=z,
                    mec="white", mew=1.2, label=f"lr {lr:g}" + ("  (selected)" if lr == chosen["lr"] else ""))
        ax.set_title(title); ax.set_xlabel("epoch"); ax.set_xticks(range(1, 11))
        if ylim:
            ax.set_ylim(*ylim)
    sel = chosen["mask_ap"]
    axes[1].scatter([chosen["epoch"]], [sel], s=230, fc="none", ec=INK, lw=1.4, zorder=5)
    axes[1].text(10.3, 0.565, f"ring = selected: lr {chosen['lr']:g}, epoch {chosen['epoch']},\nVAL mask AP {sel:.3f}",
                 ha="right", va="bottom", fontsize=10.5, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.04))
    fig.tight_layout(); fig.savefig(OUT / "M3_training.png", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- cost
def cost(hist, chosen):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for lr, h in sorted(hist.items(), reverse=True):
        color, lw, z = style_for(lr, chosen["lr"])
        t = np.cumsum([r["train_seconds"] for r in h]) / 3600
        ax.plot(t, [r["val_mask_ap"] for r in h], color=color, lw=lw, marker="o", ms=5, mec="white", mew=1.2,
                zorder=z, label=f"lr {lr:g}")
    sel = hist[chosen["lr"]]
    t_sel = sum(r["train_seconds"] for r in sel if r["epoch"] <= chosen["epoch"]) / 3600
    ax.scatter([t_sel], [chosen["mask_ap"]], s=230, fc="none", ec=INK, lw=1.4, zorder=5)
    ax.annotate(f"selected ({t_sel:.1f} h of training)", (t_sel, chosen["mask_ap"]), (2.6, 0.675),
                fontsize=10.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlim(0, 4.0); ax.set_ylim(0.55, 0.80)
    ax.legend(loc="lower right")
    ax.set_xlabel("cumulative TRAIN time (hours, RTX 4060 Laptop)")
    ax.set_title("VAL mask AP@[.50:.95] vs training cost, every setting")
    fig.tight_layout(); fig.savefig(OUT / "M3_cost.png", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- paired comparison
FINAL = RESULTS / "paired_final"


def paired():
    """Per-photo IoU: Mask R-CNN against Member 2's FINAL U-Net (ResNet-50, trial F)."""
    rows = read_csv(FINAL / "per_image.csv")
    s = np.array([float(r["unet_r50_iou"]) for r in rows]); i = np.array([float(r["maskrcnn_iou"]) for r in rows])
    d = i - s
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
    a.scatter(s, i, s=7, c=BLUE, alpha=0.30, lw=0)
    a.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    a.set_xlim(0, 1.0); a.set_ylim(0, 1.0); a.set_aspect("equal")
    a.set_xlabel("final U-Net (ResNet-50) pet IoU, per TEST photo"); a.set_ylabel("Mask R-CNN pet IoU, same photo")
    a.set_title(f"Each dot = one of {len(rows):,} TEST photos")
    a.text(0.04, 0.95, f"above the line:\nMask R-CNN better\n{(d > 1e-12).sum():,} photos", va="top", fontsize=11)
    a.text(0.96, 0.05, f"below the line:\nU-Net better\n{(d < -1e-12).sum():,} photos", ha="right", fontsize=11)

    bins = np.linspace(-1, 1, 81)
    b.hist(d, bins=bins, color=BLUE, ec="white", lw=0.6)
    b.axvline(0, color=INK2, lw=1, ls="--")
    b.axvline(np.median(d), color=INK, lw=1.4)
    b.text(np.median(d) + 0.02, b.get_ylim()[1] * 0.92, f"median {np.median(d):+.3f}", fontsize=11)
    b.set_xlim(-0.6, 0.6); b.set_yscale("log")
    b.set_xlabel("Mask R-CNN IoU − final U-Net IoU (per photo)"); b.set_ylabel("photos (log scale)")
    b.set_title("Distribution of the per-photo difference")
    fig.tight_layout(); fig.savefig(OUT / "M3_paired.png", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- at a glance
def glance(test):
    """Original U-Net, final U-Net and Mask R-CNN: accuracy and cost as small multiples."""
    summary = json.loads((FINAL / "summary.json").read_text())["models"]
    r18_test = json.loads((SEMANTIC / "test.json").read_text(encoding="utf-8-sig"))
    r18_sel = json.loads((SEMANTIC / "selected.json").read_text(encoding="utf-8-sig"))
    r50_test = json.loads((RESULTS.parent / "semantic_final" / "test.json").read_text(encoding="utf-8-sig"))
    r50_row = next(r for r in read_csv(RESULTS.parent / "semantic_round3" / "validation.csv") if r["trial"] == "F")
    selected = json.loads((RESULTS / "selected.json").read_text())["selected"]
    names = ["U-Net R18\n(original)", "U-Net R50\n(final)", "Mask R-CNN\n(R50-FPN)"]
    colors = [GREY, ORANGE, BLUE]
    panels = [("TEST pet IoU (%)", [100 * summary[k]["pooled_iou"] for k in ("unet_r18", "unet_r50", "maskrcnn")],
               "{:.2f}", "higher is better", False),
              ("Parameters (millions)", [12.511715, int(r50_row["parameters"]) / 1e6, 43.922395], "{:.1f}",
               "lower is cheaper", False),
              ("Training to selected epoch (min)", [r18_sel["train_s"] / 60, float(r50_row["train_s"]) / 60,
                                                   selected["cumulative_train_s"] / 60], "{:.1f}", "log scale", True),
              ("Inference (ms / photo)", [r18_test["ms_per_image"], r50_test["ms_per_image"], selected["ms_per_image"]],
               "{:.1f}", "log scale", True)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.3))
    for ax, (title, vals, fmt, note, log) in zip(axes, panels):
        bars = ax.bar([0, 1, 2], vals, color=colors, width=0.66, ec="white", lw=2)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.12 if log else v + (2 if "IoU" in title else max(vals) * 0.02),
                    fmt.format(v), ha="center", va="bottom", fontsize=10.5, fontweight="bold")
        ax.set_xticks([0, 1, 2], names, fontsize=9.2); ax.set_title(title, fontsize=11.5)
        ax.grid(axis="x", visible=False)
        if log:
            ax.set_yscale("log"); ax.set_ylim(min(vals) / 3, max(vals) * 6)
        elif "IoU" in title:
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(0, max(vals) * 1.2)
        ax.text(0.5, -0.27, note, transform=ax.transAxes, ha="center", fontsize=10, color=INK2)
    fig.text(0.01, -0.09, "IoU pooled over the same 3,669 TEST photos (256 × 256 grid, border = non-pet). "
             "U-Net timings: RTX 4050 Laptop, batched, bf16 (TEST).\nMask R-CNN: RTX 4060 Laptop, one photo at a time, "
             "fp32, including post-processing (VAL). Grey = the original U-Net, kept as a historical baseline.",
             fontsize=9.5, color=INK2)
    fig.tight_layout(); fig.savefig(OUT / "M3_glance.png", bbox_inches="tight"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((RESULTS / "selected.json").read_text())["selected"]
    test = json.loads((RESULTS / "test.json").read_text())
    hist = runs()
    architecture(); training(hist, chosen); cost(hist, chosen); paired(); glance(test)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
