"""Smoke test: does the whole pipeline work end to end? NOT an experiment.

Overfits 4 TRAIN photos for a few dozen steps, then checks losses, prediction
shapes, empty detections and checkpoint save/reload.

python -m src.instance.smoke
"""
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

from .common import LOSSES, seed_all, to_device
from .data import PetInstanceDataset, collate
from .model import build_model, count_parameters

OUT = Path("results/instance/smoke")
CKPT = Path(".cache/instance/smoke.pt")


def main(steps=60, lr=0.0025, warmup=15):
    seed_all()
    device = torch.device("cuda")
    train = PetInstanceDataset("train", train=True)
    small = torch.utils.data.Subset(train, range(4))
    loader = torch.utils.data.DataLoader(small, batch_size=2, shuffle=True, collate_fn=collate)

    model = build_model().to(device)
    params = count_parameters(model)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                          lr=lr, momentum=0.9, weight_decay=1e-4)
    # Warm-up: LR rises linearly from 0.1% to 100% over the first `warmup` steps,
    # so the randomly initialised new heads cannot blow the network up early.
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.001, total_iters=warmup)

    # ---- 1. train a few steps, log the 5 losses ----
    history = []
    model.train()
    while len(history) < steps:
        for images, targets in loader:
            images, targets = to_device(images, targets, device)
            losses = model(images, targets)
            total = sum(losses.values())
            if not torch.isfinite(total):
                raise FloatingPointError(f"Non-finite loss at step {len(history)}: {losses}")
            opt.zero_grad(); total.backward(); opt.step(); sched.step()
            history.append({k: losses[k].item() for k in LOSSES} | {"total": total.item()})
            if len(history) == steps:
                break
    finite = all(math.isfinite(v) for h in history for v in h.values())
    first = np.mean([h["total"] for h in history[:5]])
    last = np.mean([h["total"] for h in history[-5:]])

    # ---- 2. predict on VAL photos + a blank photo ----
    model.eval()
    val = PetInstanceDataset("val")
    photos = [val[i][0] for i in range(2)] + [torch.zeros(3, 300, 400)]  # blank: expect few/no pets
    with torch.no_grad():
        outputs = model([p.to(device) for p in photos])
    shapes_ok = all(
        o["masks"].shape == (len(o["scores"]), 1, *p.shape[1:]) and o["boxes"].shape == (len(o["scores"]), 4)
        and (o["labels"] == 1).all() and ((o["scores"] >= 0) & (o["scores"] <= 1)).all()
        for o, p in zip(outputs, photos))

    # ---- 3. checkpoint save + reload gives identical predictions ----
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict()}, CKPT)
    again = build_model(pretrained=False).to(device).eval()
    again.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True)["state_dict"])
    with torch.no_grad():
        outputs2 = again([p.to(device) for p in photos])
    saved = model.state_dict()
    weights_identical = (saved.keys() == again.state_dict().keys() and
                         all(torch.equal(saved[k], v) for k, v in again.state_dict().items()))
    same_counts = all(len(a["scores"]) == len(b["scores"]) for a, b in zip(outputs, outputs2))
    max_diff = max([(a["masks"] - b["masks"]).abs().max().item() for a, b in zip(outputs, outputs2)
                    if same_counts and len(a["scores"])] + [0.0])

    report = dict(
        note="Smoke test only: 4 TRAIN photos, not an experiment or accuracy estimate.",
        steps=steps, batch=2, lr=lr, warmup_steps=warmup, min_size=800, device=torch.cuda.get_device_name(0),
        parameters=params, losses_finite=finite, total_loss_first5=first, total_loss_last5=last,
        loss_decreased=bool(last < first), prediction_shapes_ok=bool(shapes_ok),
        detections_per_photo=[len(o["scores"]) for o in outputs],
        blank_photo_detections_above_0_5=int((outputs[2]["scores"] >= 0.5).sum()),
        reload_weights_identical=bool(weights_identical), reload_same_detection_counts=bool(same_counts),
        reload_max_mask_probability_diff=max_diff)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "smoke.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    # ---- figures ----
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, key in zip(axes.flat, LOSSES + ["total"]):
        ax.plot([h[key] for h in history], marker=".")
        ax.axvspan(0, warmup, color="orange", alpha=.15, label="warm-up")
        ax.set_title(key + ("  (sum of all 5)" if key == "total" else ""))
        ax.set_xlabel("training step")
    fig.suptitle("Smoke test: the 5 Mask R-CNN losses while overfitting 4 TRAIN photos", fontsize=14, weight="bold")
    fig.tight_layout(); fig.savefig(OUT / "smoke_losses.png", dpi=85); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    titles = [val.image_id(0) + " (VAL)", val.image_id(1) + " (VAL)", "blank black photo"]
    for ax, p, o, title in zip(axes, photos, outputs, titles):
        ax.imshow(p.permute(1, 2, 0).numpy())
        for box, score, mask in zip(o["boxes"].cpu(), o["scores"].cpu(), o["masks"].cpu()):
            if score < 0.5:
                continue
            m = (mask[0] >= 0.5).numpy(); ov = np.zeros((*m.shape, 4)); ov[m] = [1, .55, 0, .45]; ax.imshow(ov)
            x1, y1, x2, y2 = box.tolist()
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime", lw=2.5))
            ax.text(x1, y1 - 5, f"pet {score:.2f}", bbox=dict(fc="lime", ec="none"))
        ax.set_title(title); ax.axis("off")
    fig.suptitle("Smoke test predictions after only 60 steps on 4 photos (wiring check, not quality)",
                 fontsize=13, weight="bold")
    fig.tight_layout(); fig.savefig(OUT / "smoke_predictions.png", dpi=85); plt.close(fig)


if __name__ == "__main__":
    main()
