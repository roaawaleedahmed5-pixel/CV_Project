"""Audit the round-two checkpoints and render the validation-only comparison."""
import numpy as np
from PIL import Image

from .data import OUT, COLORS, digest, rows, save
from .metrics import scores, confusion
from .paired import write_csv
from .report import diagram, canvas, label, TEAL, INK, GRAY, BLUE
from .round2 import DEST, TRIALS, get, load, read
from .train import epoch, restore

EXAMPLES = (0, 170, 410, 600)
MEASURES = ("mean_iou", "pet_iou", "background_iou", "border_iou", "pixel_accuracy")


def checked(stats):
    cm = np.asarray(stats["confusion"])
    if cm.sum() != stats["n"]*256*256 or any(stats[k] != v for k, v in scores(cm).items()):
        raise ValueError("Pixel counts disagree with log")
    return {k: stats[k] for k in MEASURES}


def compare_runs():
    ref = read("selected.json")
    flat = []
    best = []
    runs = []
    for code in ["Original", *TRIALS]:
        if code == "Original":
            cfg = dict(depth=18, lr=ref["lr"], weighted=False, augment=False)
            log, peak = [ref], ref
            count = read("experiment.json")["params"]
        else:
            run = get(code+".json")
            if not run["complete"] or digest(DEST/run["checkpoint"]) != run["sha256"]:
                raise ValueError(f"Incomplete or changed trial {code}")
            cfg, log, count = run["config"], run["history"], run["parameters"]
            peak = max(log, key=lambda r: r["val"]["mean_iou"])
            if peak["epoch"] != run["best_epoch"]:
                raise ValueError("Incorrect best epoch")
            runs.append(run)
        info = dict(trial=code, depth=cfg["depth"], parameters=count,
                    initial_lr=cfg["lr"], weighted=cfg["weighted"], extra_aug=cfg["augment"])
        for r in log:
            tr, val = r["train"], r["val"]
            checked(tr)
            entry = dict(**info, epoch=r["epoch"], lr=r["lr"], peak=r is peak, train_s=r["train_s"],
                         train_ce=tr["loss"], train_miou=tr["mean_iou"], val_ce=val["loss"],
                         **checked(val), val_inference_s=val["inference_s"], ms_per_image=val["ms_per_image"],
                         delta_miou_pp=100*(val["mean_iou"]-ref["val"]["mean_iou"]))
            if r is peak:
                best.append(entry)
            if code != "Original":
                flat.append(entry)
    winner = max(best[1:], key=lambda r: r["mean_iou"])
    candidate = get("candidate.json")
    if (candidate["trial"], candidate["selected"]["epoch"]) != (winner["trial"], winner["epoch"]):
        raise ValueError("Selection disagrees with logs")
    write_csv(DEST/"validation.csv", best)
    write_csv(DEST/"epochs.csv", flat)
    return runs, best, winner


def plot(runs, best, dest=DEST, baseline_label="Original VAL score", subtitles=None):
    im, d = canvas(1510, 1060, "Validation study   /   Four U-Net training runs")
    label(d, 40, 103, "736 validation images per epoch. Circles mark the highest validation mean IoU in each run.",
          24, GRAY, anchor="lm")
    for x, text, color in [(42, "Train", BLUE), (256, "Validation", TEAL), (498, baseline_label, "#AC6300")]:
        d.line((x, 155, x+44, 155), width=5, fill=color)
        label(d, x+58, 155, text, 21, color, True, "lm")
    vals = [r[s]["mean_iou"]*100 for run in runs for r in run["history"] for s in ["train","val"]]
    lo, hi = np.floor(min(vals)/5)*5, np.ceil(max(vals)/5)*5
    for k, run in enumerate(runs):
        cfg = run["config"]
        left, top = 116+730*(k%2), 273+435*(k//2)
        title = f'{run["trial"]}    ResNet-{cfg["depth"]}    /    LR {cfg["lr"]}'
        label(d, left, top-72, title, 25, INK, True, "lm")
        subtitle = "Weighted CE" if cfg["weighted"] else "Standard CE"
        if cfg["augment"]:
            subtitle += " with extra augmentation"
        if subtitles:
            subtitle = subtitles[run["trial"]]
        label(d, left, top-35, subtitle, 21, GRAY, anchor="lm")

        def y(v):
            return top+246*(hi-100*v)/(hi-lo)

        for v in np.arange(lo, hi+.1, 5):
            row = y(v/100)
            label(d, left-14, row, f"{v:.0f}%", 19, GRAY, anchor="rm")
            d.line((left, row, left+572, row), fill="#D4DCE5", width=2)
        baseline = y(best[0]["mean_iou"])
        d.line((left, baseline, left+572, baseline), fill="#CD7800", width=3)
        for i in range(12):
            label(d, left+i*52, top+271, i+1, 19, GRAY)
        for s, color in [("train", BLUE), ("val", TEAL)]:
            pts = [(left+i*52, y(row[s]["mean_iou"])) for i,row in enumerate(run["history"])]
            d.line(pts, fill=color, width=4)
            for x, row in pts:
                d.ellipse((x-5, row-5, x+5, row+5), fill=color)
        x, row = pts[run["best_epoch"]-1]
        d.ellipse((x-11, row-11, x+11, row+11), outline=INK, width=3)
        label(d, left+285, top+303, f'Epoch {run["best_epoch"]}    /    VAL mean IoU {best[k+1]["mean_iou"]:.2%}',
              22, TEAL, True)
    im.save(dest/"curves.png")


def gallery(val, ref, new, trial, dest=DEST, reference="Original"):
    im, d = canvas(1150, 1385, "Validation masks   /   Same four images for both models")
    for i, name in enumerate(["Pet", "Background", "Border"]):
        x = [39, 186, 410][i]
        d.rectangle((x, 87, x+23, 110), fill=tuple(COLORS[i]))
        label(d, x+34, 98, name, 21, anchor="lm")
    for j, name in enumerate(["Photo", "Ground truth", reference, "Trial "+trial]):
        label(d, 167+272*j, 151, name, 22, INK, True)
    records = rows("val")
    for j, i in enumerate(EXAMPLES):
        y = 178+300*j
        for k, a in enumerate([val[i,:,:,:3], COLORS[val[i,:,:,3]], COLORS[ref[i]], COLORS[new[i]]]):
            im.paste(Image.fromarray(a), (39+272*k,y))
        label(d, 39, y+274, records[i]["image_id"], 20, GRAY, anchor="lm")
    im.save(dest/"val_examples.png")


def benchmark(path, depth, val, expected, full_res=False):
    """Warm up once and use the median of three complete VAL passes. No tuning."""
    model = restore(path, depth, full_res)
    times = []
    for repeat in range(4):
        stats, pred = epoch(model, val)
        if stats["confusion"] != expected["confusion"]:
            raise ValueError(f"Validation predictions changed for {path}")
        if repeat:
            times.append(stats["ms_per_image"])
    return pred, dict(ms_per_image=times, median_ms_per_image=float(np.median(times)))


def main():
    runs, best, winner = compare_runs()
    plot(runs, best)
    diagram(DEST, winner['depth'], winner['parameters'])
    baseline, candidate = read("selected.json"), get("candidate.json")
    val = load("val")
    base_path, new_path = OUT/baseline["checkpoint"], DEST/candidate["checkpoint"]
    if digest(base_path) != baseline["sha256"] or digest(new_path) != candidate["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    ref, timing_ref = benchmark(base_path, 18, val, baseline["val"])
    new, timing_new = benchmark(new_path, winner["depth"], val, candidate["selected"]["val"])
    data = val.cpu().numpy()
    gallery(data, ref, new, winner["trial"])
    per_image = []
    for i, row in enumerate(rows("val")):
        record = {"image_id": row["image_id"]}
        for name, pred in [("original", ref[i]), ("candidate", new[i])]:
            cm = confusion(data[i, ..., 3], pred)
            for j, cls in enumerate(["pet","background","border"]):
                hit = int(cm[j, j])
                union = int(cm[j].sum()+cm[:,j].sum()-hit)
                record[f"{name}_{cls}_iou"] = hit/union if union else None
        per_image.append(record)
    write_csv(DEST/"val_per_image.csv", per_image)
    summary = dict(scope="VAL only", winner=winner["trial"], deltas_in_percentage_points={
        k:100*(winner[k]-best[0][k]) for k in MEASURES}, examples=EXAMPLES,
        completed_epochs=sum(len(run["history"]) for run in runs),
        train_seconds=sum(run["history"][-1]["train_s"] for run in runs),
        validation_seconds=sum(r["val"]["seconds"] for run in runs for r in run["history"]),
        benchmark=dict(original=timing_ref, candidate=timing_new),
        checkpoint_counts_reproduced=True)
    save(DEST/"summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
