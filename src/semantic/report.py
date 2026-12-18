"""Render Table 2.2 and figures offline from the saved run."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data import OUT, CACHE, CLASSES, COLORS, rows
from .paired import read_json, write_csv
from .metrics import scores

INK, TEAL, BLUE, GRAY = "#183253", "#007B72", "#4355B5", "#51647A"


@lru_cache(None)
def font(size, bold=False):
    for family in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else
                   ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def label(draw, x, y, value, size=23, color=INK, bold=False, anchor="mm"):
    draw.text((x, y), str(value), font=font(size, bold), fill=color, anchor=anchor)


def canvas(w, h, title):
    im = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(im)
    label(draw, 40, 46, title, 34, INK, True, "lm")
    return im, draw


def gallery(name, examples, headers):
    binary = len(headers) == 4
    title = ("Paired TEST masks" if binary else "TRAIN annotation check" if name == "overlays.png"
             else "TEST predictions")
    im, d = canvas(70+270*len(headers), 175 + 300*len(examples), title)
    if not binary:
        for i, (text, color) in enumerate(zip(CLASSES, COLORS)):
            x = [36, 185, 428][i]
            d.rectangle((x, 86, x+22, 108), fill=tuple(color))
            label(d, x+34, 96, text.title(), 21, anchor="lm")
    for j, header in enumerate(headers):
        label(d, 164+270*j, 145, header, 22, INK, True)
    for i, (key, panels) in enumerate(examples):
        y = 170 + 300*i
        for j, panel in enumerate(panels):
            im.paste(Image.fromarray(panel), (36+270*j, y))
        label(d, 36, y+272, key, 19, GRAY, anchor="lm")
    im.save(OUT / name)


def diagram(dest=OUT, depth=18, parameters=12511715, full_res=False, filename="architecture.png"):
    im, d = canvas(1480, 900, f"U-Net   /   ResNet-{depth} encoder")
    label(d, 40, 99, f"256 × 256 RGB     •     {parameters:,} trainable parameters     •     No frozen layers",
          25, GRAY, anchor="lm")

    def box(x, y, title, shape, fill):
        d.rounded_rectangle((x-228, y-45, x+228, y+45), radius=12, fill=fill)
        label(d, x, y-17, title, 24, "white", True)
        label(d, x, y+17, shape, 22, "white")

    def arrow(x, y, xx, yy, color=GRAY):
        angle = np.arctan2(yy-y, xx-x)
        d.line((x, y, xx, yy), fill=color, width=4)
        d.polygon([(xx, yy)]+[(xx-16*np.cos(angle+a), yy-16*np.sin(angle+a))
                              for a in [-.52, .52]], fill=color)

    label(d, 300, 158, "ImageNet weights  /  fine-tuned", 24, BLUE, True)
    label(d, 1180, 158, "New decoder and 1 × 1 head", 24, TEAL, True)
    enc = ["Stem • 7 × 7 convolution", "Pool + stage 1", "Stage 2", "Stage 3", "Stage 4 • bottleneck"]
    for i, (name, channels) in enumerate(zip(enc, [64, 64, 128, 256, 512])):
        y = 242 + 125*i
        s = 128 >> i
        if depth == 50 and i > 0:
            channels = f"{4*channels} to {channels} via 1×1"
        box(300, y, name, f"{s} × {s} × {channels}", BLUE)
        if i < 4:
            arrow(300, y+45, 300, y+79)
            arrow(530, y, 950, y, "#7388A6")
            label(d, 740, y-24, "Skip • concatenate", 20, GRAY)
            box(1180, y, f"Upsample + block {4-i}", f"{s} × {s} × {[32,48,64,128][i]}", TEAL)
            if i > 0:
                arrow(1180, y-45, 1180, y-79)
    d.line((530, 742, 740, 742, 740, 677, 1180, 677), fill=GRAY, width=4)
    arrow(1180, 677, 1180, 663)
    d.line((1410, 242, 1443, 242, 1443, 742), fill=INK, width=4)
    arrow(1443, 742, 1410, 742, INK)
    head = "RGB refinement + 1×1 head" if full_res else "Head + bilinear upsampling"
    box(1180, 742, head, "256 × 256 × 3 logits", INK)
    detail = "Each decoder block doubles resolution, joins the matching skip, then applies two 3 × 3 convolutions with BN and ReLU."
    if depth == 50:
        detail = "Four new 1×1 projections feed the decoder. The next encoder stage uses the original, wider features."
    if full_res:
        detail = "The last block upsamples to 256 × 256, joins RGB and applies two 3 × 3 convolutions with 16 channels before the head."
    label(d, 40, 825, detail,
          22, GRAY, anchor="lm")
    label(d, 40, 864, "Output order   /   Pet, background, border. The highest score assigns each pixel its class.",
          22, INK, True, "lm")
    im.save(dest / filename)


def curves(history, best):
    im, d = canvas(1460, 970, "Learning curves   /   2,944 TRAIN and 736 VAL images")
    rates = sorted({r["lr"] for r in history})
    for j, lr in enumerate(rates):
        x = 104+710*j
        label(d, x+280, 118, f"Learning rate {lr}", 26, INK, True)
        data = [r for r in history if r["lr"] == lr]
        for k, (key, title) in enumerate([("loss", "Pixel cross-entropy"), ("mean_iou", "Mean IoU (%)")]):
            y = 210+370*k
            label(d, x, y-43, title, 22, GRAY, True, "lm")
            scale = 100 if k else 1
            values = [r[s][key]*scale for r in history for s in ("train", "val")]
            step = 5 if k else .1
            lo = np.floor(min(values)/step)*step
            hi = np.ceil(max(values)/step)*step
            def height(v):
                return y+245*(hi-v)/(hi-lo)
            for tick in np.linspace(lo, hi, 5):
                yy = height(tick)
                d.line((x, yy, x+564, yy), fill="#D4DCE5", width=2)
                label(d, x-14, yy, f"{tick:.2f}", 18, GRAY, anchor="rm")
            for i in range(5):
                label(d, x+141*i, y+270, i+1, 19, GRAY)
            for s, color in [("train", BLUE), ("val", TEAL)]:
                points = [(x+141*i, height(r[s][key]*scale)) for i,r in enumerate(data)]
                d.line(points, fill=color, width=5)
                for i, (a,b) in enumerate(points):
                    d.ellipse((a-6,b-6,a+6,b+6), fill=color)
                    if k and s == "val" and lr == best["lr"] and i+1 == best["epoch"]:
                        d.ellipse((a-13,b-13,a+13,b+13), outline="#CD7800", width=4)
        label(d, x+280, 885, "Epoch", 21, GRAY)
    for x, text, color in [(400, "TRAIN", BLUE), (620, "VAL", TEAL), (810, "Selected VAL checkpoint", "#AC6300")]:
        label(d, x, 927, text, 22, color, True, "lm")
    im.save(OUT / "learning_curves.png")


def summary_plot(history, best, test):
    im, d = canvas(1490, 750, "Validation cost and pixel errors")
    label(d, 70, 113, "VAL pixel accuracy by training time", 25, INK, True, "lm")
    lowest = min(r["val"]["pixel_accuracy"] for r in history)*100
    low = min(88, int(lowest))
    high = max(93, max(r["val"]["pixel_accuracy"] for r in history)*100+1)
    xmax = int(max(r["train_s"] for r in history)//20+1)*20
    for i in range(6):
        y = 190+78*i
        label(d, 95, y, f"{high-(high-low)*i/5:.1f}%", 19, GRAY, anchor="rm")
        d.line((108, y, 666, y), fill="#D4DCE5", width=2)
        label(d, 108+i*111.6, 605, f"{i*xmax/5:.0f}", 19, GRAY)
    for i, lr in enumerate(sorted({r["lr"] for r in history})):
        color = [BLUE, TEAL][i]
        label(d, 225+260*i, 700, f"LR {lr}", 22, color, True)
        points = [(108+558*r["train_s"]/xmax, 190+390*(high-r["val"]["pixel_accuracy"]*100)/(high-low))
                  for r in history if r["lr"] == lr]
        d.line(points, fill=color, width=4)
        for x, y in points:
            d.ellipse((x-7, y-7, x+7, y+7), fill=color)
    label(d, 375, 649, "Cumulative TRAIN time (s)", 21, GRAY)
    label(d, 820, 113, "TEST confusion by true class", 25, INK, True, "lm")
    matrix = np.array(test["confusion"])
    for i, name in enumerate(CLASSES):
        label(d, 926, 255+130*i, name.title(), 21, INK, True, "rm")
        label(d, 1020+160*i, 164, name.title(), 21, INK, True)
        for j, value in enumerate(matrix[i] / matrix[i].sum()):
            x, y = 1020+160*j, 255+130*i
            fill = tuple(int(c) for c in (np.array([238,246,247])*(1-value)+np.array([0,96,92])*value))
            d.rectangle((x-78,y-63,x+78,y+63),fill=fill)
            label(d, x, y, f"{value:.1%}", 24, "white" if value > .52 else INK, True)
    label(d, 1110, 649, "Rows show truth. Columns show prediction.", 21, GRAY)
    im.save(OUT / "cost_confusion.png")


def report():
    history, best, test, lock = [read_json(OUT/f"{name}.json") for name in
                                ("history", "selected", "test", "before_test")]
    table = []
    for r, split, stats in [(r, "VAL", r["val"]) for r in history] + [(best, "TEST", test)]:
        metrics = scores(np.array(stats["confusion"]))
        if any(stats[k] != v for k,v in metrics.items()):
            raise ValueError("Stored metrics disagree with counts")
        table.append(dict(model="U-Net ResNet-18", split=split, images=stats["n"],
                          learning_rate=r["lr"], epoch=r["epoch"],
                          chosen=(r["epoch"],r["lr"]) == (best["epoch"],best["lr"]),
                          **{k:round(metrics[k], 8) for k in
                             ["mean_iou","pet_iou","background_iou","border_iou","pixel_accuracy"]},
                          cumulative_train_s=round(r["train_s"], 5),
                          inference_s=round(stats["inference_s"], 5),
                          ms_per_image=round(stats["ms_per_image"], 5)))
    write_csv(OUT / "table_2_2.csv", table)
    write_csv(OUT / "curves.csv", [dict(lr=r["lr"], epoch=r["epoch"], split=s,
              **{k:v for k,v in r[s].items() if k != "confusion"}) for r in history for s in ["train", "val"]])
    diagram()
    curves(history, best)
    summary_plot(history, best, test)
    train = []
    for path in sorted(OUT.glob("train_*.png")):
        with Image.open(path) as im:
            train.append((path.stem[6:], np.hsplit(np.array(im), 3)))
    gallery("overlays.png", train, ["TRAIN photo", "Overlay", "Trimap"])
    data = np.load(CACHE / "test.npy", mmap_mode="r")
    records = rows("test")
    examples = []
    for i in lock["protocol"]["example_indices_zero_based"]:
        key = records[i]["image_id"]
        with Image.open(OUT / "trimaps" / (key + ".png")) as f:
            examples.append((key, [data[i,...,:3], COLORS[data[i,...,3]], COLORS[np.array(f)]]))
    gallery("predictions.png", examples, ["Photo", "Ground truth", "Prediction"])


if __name__ == "__main__":
    report()
