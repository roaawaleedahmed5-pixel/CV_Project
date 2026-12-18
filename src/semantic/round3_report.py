"""Compare matched VAL results for D through G without consulting TEST."""
import numpy as np
import torch

from .data import digest, rows, save
from .metrics import confusion
from .paired import read_json, write_csv
from .report import diagram
from .round3 import DEST, PRIOR, TRIALS
from .train import load, SEED
from .val_report import benchmark, checked, gallery, plot, MEASURES

NOTES = {"D": "Previous best", "E": "Full-resolution refinement",
         "F": "Encoder LR 0.00005, other layers 0.0004", "G": "Multiscale and adjusted border weight"}


def collect():
    logs, flat, peaks = [], [], []
    for code in NOTES:
        folder = PRIOR if code == "D" else DEST
        run = read_json(folder / f"{code}.json")
        cfg = run["config"]
        peak = max(run["history"], key=lambda r: r["val"]["mean_iou"])
        if (not run["complete"] or not run["verified"] or run["best_epoch"] != peak["epoch"]
                or digest(folder / run["checkpoint"]) != run["sha256"]):
            raise ValueError(f"Invalid saved trial {code}")
        if code in TRIALS and cfg != TRIALS[code]:
            raise ValueError("Protocol differs from training log")
        for r in run["history"]:
            train, val = r["train"], r["val"]
            checked(train)
            entry = dict(trial=code, depth=cfg["depth"], parameters=run["parameters"],
                         epoch=r["epoch"], peak=r is peak, initial_encoder_lr=cfg.get("encoder_lr", cfg["lr"]),
                         initial_decoder_lr=cfg["lr"], encoder_lr=r.get("encoder_lr", r["lr"]),
                         decoder_lr=r["lr"], train_s=r["train_s"], train_loss=train["loss"],
                         train_miou=train["mean_iou"], val_loss=val["loss"], **checked(val),
                         val_inference_s=val["inference_s"], ms_per_image=val["ms_per_image"])
            flat.append(entry)
            if r is peak:
                peaks.append(entry)
        logs.append(run)
    return logs, flat, peaks


def miou(cms):
    hits = np.diagonal(cms, axis1=-2, axis2=-1)
    return np.mean(hits/(cms.sum(axis=-1)+cms.sum(axis=-2)-hits), axis=-1)


def paired_deltas(matrices, draws=2000):
    """Paired resampling by image. Pool counts before each class ratio."""
    rng = np.random.default_rng(SEED)
    n = matrices["D"].shape[0]
    results = {k: [] for k in matrices}
    for offset in range(0, draws, 100):
        indices = rng.integers(0, n, (min(100, draws-offset), n))
        for code, cm in matrices.items():
            results[code].extend(miou(cm[indices].sum(axis=1)))
    reference = np.array(results["D"])
    return {k: np.percentile((v-reference)*100, [2.5, 97.5]).tolist()
            for k, v in results.items()}


def main():
    torch.set_num_threads(4)
    logs, flat, peaks = collect()
    winner = max(peaks, key=lambda r: r["mean_iou"])
    challenger = max(peaks[1:], key=lambda r: r["mean_iou"])["trial"]
    picked = read_json(DEST/"candidate.json")
    if (picked["trial"], picked["selected"]["epoch"]) != (winner["trial"], winner["epoch"]):
        raise ValueError("Selection mismatch")
    write_csv(DEST/"epochs.csv", flat)
    plot(logs, [peaks[0], *peaks], DEST, "Trial D peak", NOTES)
    val = load("val")
    data = val.cpu().numpy()
    records = [dict(image_id=r["image_id"]) for r in rows("val")]
    predictions, matrices, timings = {}, {}, {}
    for run, row in zip(logs, peaks):
        code, cfg = run["trial"], run["config"]
        full = cfg.get("full_res", False)
        diagram(DEST, cfg["depth"], run["parameters"], full, f"architecture_{code}.png")
        folder = PRIOR if code == "D" else DEST
        expected = run["history"][run["best_epoch"]-1]["val"]
        pred, times = benchmark(folder/run["checkpoint"], cfg["depth"], val, expected, full)
        timings[code] = times
        row["median_ms_per_image"] = times["median_ms_per_image"]
        if code in ("D", challenger):
            predictions[code] = pred
        cms = np.array([confusion(a, b) for a, b in zip(data[..., 3], pred)])
        if cms.sum(0).tolist() != expected["confusion"]:
            raise ValueError(f"Wrong pixel counts for {code}")
        pooled = cms.sum(0)
        row["border_precision"] = pooled[2, 2] / pooled[:, 2].sum()
        row["border_recall"] = pooled[2, 2] / pooled[2, :].sum()
        matrices[code] = cms
        for item, cm in zip(records, cms):
            for j, name in enumerate(["pet", "background", "border"]):
                u = cm[j].sum()+cm[:,j].sum()-cm[j,j]
                item[code+"_"+name] = cm[j,j]/u if u else None
        print(code, times, flush=True)
    intervals = paired_deltas(matrices)
    for row in peaks:
        row["change_pp"] = 100*(row["mean_iou"] - peaks[0]["mean_iou"])
        row["p025_pp"], row["p975_pp"] = intervals[row["trial"]]
    write_csv(DEST/"validation.csv", peaks)
    write_csv(DEST/"val_per_image.csv", records)
    gallery(data, predictions["D"], predictions[challenger], challenger, DEST, "Trial D")
    save(DEST/"summary.json", dict(
        scope="VAL only", winner=picked["trial"], best_new=challenger, benchmark=timings,
        deltas_pp={m: 100*(winner[m] - peaks[0][m]) for m in MEASURES},
        resampling="2000 paired image bootstrap draws, seed 42, descriptive conditional on selected checkpoints",
        completed_new_epochs=sum(len(r["history"]) for r in logs[1:]),
        train_seconds=sum(r["history"][-1]["train_s"] for r in logs[1:]),
        validation_seconds=sum(e["val"]["seconds"] for r in logs[1:] for e in r["history"])))


if __name__ == "__main__":
    main()
