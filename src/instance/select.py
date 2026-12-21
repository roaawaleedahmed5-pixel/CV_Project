"""Choose the final model on VAL only, then freeze the choice before TEST.

python -m src.instance.select

Rule (fixed before any run): highest VAL mask AP@[0.50:0.95] over every
(learning rate, epoch); ties go to the earlier epoch, then the smaller LR.
Writes results/instance/selected.json (with the checkpoint's SHA-256),
table_2_3.csv (every VAL setting tried) and val_curves.png.
"""
import csv
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import CACHE, RESULTS, sha256, write_json


def load_runs():
    runs = {}
    for summary in sorted((RESULTS / "runs").glob("*/summary.json")):
        s = json.loads(summary.read_text())
        if s.get("smoke"):
            continue
        with (summary.parent / "history.csv").open() as f:
            runs[s["run"]] = (s, [{k: float(v) if k != "best_so_far" else v == "True" for k, v in r.items()}
                                  for r in csv.DictReader(f)])
    if not runs:
        raise SystemExit("No completed (non-smoke) runs in results/instance/runs/")
    return runs


def main():
    if (RESULTS / "test.json").exists():
        raise SystemExit("TEST was already evaluated: the selection is frozen.")
    runs = load_runs()
    rows = [dict(model="Mask R-CNN R50-FPN", split="VAL", lr=s["lr"], epoch=int(h["epoch"]),
                 box_ap50=h["val_box_ap50"], box_ap=h["val_box_ap"], mask_ap50=h["val_mask_ap50"],
                 mask_ap=h["val_mask_ap"], ms_per_image=h["val_ms_per_image"],
                 cumulative_train_s=sum(x["train_seconds"] for x in hist if x["epoch"] <= h["epoch"]))
            for s, hist in runs.values() for h in hist]
    best = max(rows, key=lambda r: (r["mask_ap"], -r["epoch"], -r["lr"]))
    run_name = f"lr_{best['lr']:g}"
    summary = runs[run_name][0]
    if summary["best_epoch"] != best["epoch"]:
        raise RuntimeError("Saved best checkpoint does not match the selected epoch")
    ckpt = CACHE / "runs" / run_name / "best.pt"
    final = CACHE / "selected.pt"
    shutil.copyfile(ckpt, final)
    digest = sha256(final)
    if digest != summary["best_checkpoint_sha256"]:
        raise RuntimeError("Checkpoint changed since training")
    for r in rows:
        r["chosen"] = r is best

    with (RESULTS / "table_2_3.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    write_json(RESULTS / "selected.json", dict(
        rule="highest VAL mask AP@[0.50:0.95]; ties: earlier epoch, then smaller LR",
        selected=best, checkpoint=str(final), checkpoint_sha256=digest,
        runs={k: dict(lr=s["lr"], epochs=s["epochs_run"], best_epoch=s["best_epoch"],
                      total_train_seconds=s["total_train_seconds"]) for k, (s, _) in runs.items()}))

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for name, (s, hist) in runs.items():
        ep = [h["epoch"] for h in hist]
        ax[0].plot(ep, [h["val_mask_ap"] for h in hist], marker="o", label=f"lr {s['lr']:g}")
        ax[1].plot(ep, [h["total_loss"] for h in hist], marker="o", label=f"lr {s['lr']:g}")
    ax[0].scatter([best["epoch"]], [best["mask_ap"]], s=250, facecolors="none", edgecolors="r", lw=2,
                  label="selected")
    ax[0].set_title("VAL mask AP@[0.50:0.95]"); ax[1].set_title("TRAIN total loss")
    for a in ax:
        a.set_xlabel("epoch"); a.legend()
    fig.tight_layout(); fig.savefig(RESULTS / "val_curves.png", dpi=90); plt.close(fig)
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
