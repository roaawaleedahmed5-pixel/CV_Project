"""Exploratory TRAIN/VAL follow-up. Never opens the TEST cache or changes round one."""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import OUT, save, digest
from .train import DEVICE, AMP, BATCH, SEED, build, restore, read, load, epoch, now

DEST = Path(os.environ.get("PET_SEG_ROUND2", "results/semantic_round2"))
TRIALS = {
    "A": dict(depth=18, lr=.0001, weighted=False, augment=False),
    "B": dict(depth=18, lr=.0003, weighted=True, augment=False),
    "C": dict(depth=18, lr=.0003, weighted=True, augment=True),
    "D": dict(depth=34, lr=.0001, weighted=True, augment=True),
}
LIMIT, PATIENCE = 12, 3


def weights(counts):
    """Modest rare-class boost, in pet, background, border order."""
    counts = np.asarray(counts, dtype=float)
    if counts.shape != (3,) or (counts <= 0).any():
        raise ValueError("Need three positive TRAIN pixel counts")
    return (counts.max()/counts)**.25


def warp(batch, theta, padding="border"):
    """Use exactly the same coordinates for the image and its categorical target."""
    x = batch.permute(0, 3, 1, 2).float()
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    rgb = F.grid_sample(x[:, :3], grid, mode="bilinear", padding_mode=padding, align_corners=False)
    mask = F.grid_sample(x[:, 3:], grid, mode="nearest", padding_mode=padding, align_corners=False)
    return rgb.permute(0, 2, 3, 1), mask.permute(0, 2, 3, 1)


def jitter(batch, generator, multiscale=False):
    # Isolate augmentation RNG so B and C have the same shuffle and flip stream.
    u = torch.rand((8, len(batch)), generator=generator, device=batch.device)
    scale = 1 - .18*u[1]*(u[0] < .6)
    if multiscale:
        scale = 1 + (.5*u[1] - .32)*(u[0] < .8)
    zero = torch.zeros_like(scale)
    theta = torch.stack([scale, zero, (1-scale)*(2*u[2]-1),
                         zero, scale, (1-scale)*(2*u[3]-1)], 1).view(-1, 2, 3)
    rgb, mask = warp(batch, theta, "reflection" if multiscale else "border")
    gain = (.85 + .30*u[4]).view(-1, 1, 1, 1)
    contrast = (.85 + .30*u[5]).view(-1, 1, 1, 1)
    changed = ((rgb-127.5)*contrast+127.5)*gain
    rgb = torch.where((u[6] < .7).view(-1, 1, 1, 1), changed, rgb)
    return torch.cat([rgb.clamp(0, 255).round(), mask], -1).byte()


def get(name):
    return json.loads((DEST / name).read_text(encoding="utf-8-sig"))


def verify(path, depth, val, expected, full_res=False):
    result, pred = epoch(restore(path, depth, full_res), val)
    if result["confusion"] != expected["confusion"]:
        raise ValueError("Reopened checkpoint disagrees with saved VAL confusion matrix")
    return pred


def optimizer_for(model, cfg):
    if "encoder_lr" in cfg:
        encoder = list(model.encoder.parameters())
        other = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
        opt = torch.optim.AdamW([dict(params=encoder, lr=cfg["encoder_lr"]),
                                 dict(params=other, lr=cfg["lr"])], weight_decay=.01)
        # Keep the two rates in the same ratio down to their respective 5% floors.
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda t: .05 + .475*(1 + math.cos(math.pi*t/LIMIT)))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=LIMIT, eta_min=cfg["lr"]*.05)
    return opt, sched


def fit(key, cfg, train, val, class_weights, dest=DEST):
    path = dest / f"{key}.pt"
    log = dest / f"{key}.json"
    if log.exists():
        result = json.loads(log.read_text())
        if result["complete"]:
            if digest(path) != result["sha256"]:
                raise ValueError(f"Checkpoint hash mismatch for {key}")
            return result
        raise ValueError(f"Incomplete trial {key}. Archive its files before restarting it.")
    torch.manual_seed(SEED)
    full_res = cfg.get("full_res", False)
    model = build(True, cfg["depth"], full_res)
    opt, sched = optimizer_for(model, cfg)
    rng = torch.Generator(device=DEVICE).manual_seed(SEED)
    aug = (lambda batch: jitter(batch, rng, cfg.get("multiscale", False))) if cfg["augment"] else None
    history = []
    result = dict(trial=key, config=cfg, started=now(), complete=False, history=history,
                  parameters=sum(p.numel() for p in model.parameters()))
    best = None
    total = 0.
    for e in range(1, LIMIT+1):
        lr = opt.param_groups[-1]["lr"]
        tr, _ = epoch(model, train, opt, class_weights=class_weights if cfg["weighted"] else None,
                      augment=aug)
        va, _ = epoch(model, val)
        total += tr["seconds"]
        row = dict(epoch=e, lr=lr, train=tr, val=va, train_s=total, ended=now())
        if "encoder_lr" in cfg:
            row["encoder_lr"] = opt.param_groups[0]["lr"]
        history.append(row)
        if best is None or va["mean_iou"] > best["val"]["mean_iou"]:
            best = row
            tmp = path.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.replace(path)
        result["best_epoch"] = best["epoch"]
        save(log, result)
        print(key, e, "mIoU", round(va["mean_iou"], 6), "border", round(va["border_iou"], 6),
              "best", best["epoch"], "TRAIN s", round(total, 2), flush=True)
        if e-best["epoch"] >= PATIENCE:
            break
        sched.step()
    del opt, sched, model
    verify(path, cfg["depth"], val, best["val"], full_res)
    result.update(complete=True, stopped_early=e < LIMIT, verified=True,
                  checkpoint=path.name, sha256=digest(path), bytes=path.stat().st_size, ended=now())
    save(log, result)
    return result


def run():
    torch.set_num_threads(4)
    if DEST.resolve() == OUT.resolve():
        raise ValueError("Use a separate round-two directory")
    train, val = load("train"), load("val")
    checked = read("data_checks.json")
    baseline = read("selected.json")
    if digest(OUT/"best.pt") != baseline["sha256"]:
        raise ValueError("Round-one checkpoint changed")
    counts = checked["train"]["pixels"]
    w = weights(counts)
    plan = dict(trials=TRIALS, epochs=LIMIT, patience=PATIENCE, seed=SEED, batch=BATCH,
                selection="highest pooled VAL mean IoU, first occurrence wins ties",
                scheduler="cosine per epoch, T_max=12, minimum 5% of initial rate",
                optimizer="AdamW, weight decay 0.01", pretrained="IMAGENET1K_V1, all trainable",
                base="ImageNet normalization, paired horizontal flip p=0.5",
                extra="60% random square crop retaining 82-100% of side, 70% gain and contrast 0.85-1.15",
                loss="TRAIN pixel cross-entropy, optional inverse fourth-root weights. VAL unweighted.",
                train_counts=counts, weights=w.tolist(), device=torch.cuda.get_device_name() if DEVICE=="cuda" else DEVICE,
                torch=str(torch.__version__), cuda=torch.version.cuda, bfloat16=AMP,
                source_checks={s:checked[s]["sha256"] for s in ("train","val")},
                baseline_sha256=baseline["sha256"], baseline_val=baseline["val"]["mean_iou"])
    if (DEST/"plan.json").exists() and get("plan.json") != plan:
        raise ValueError("Plan changed. Set PET_SEG_ROUND2 to a fresh path")
    save(DEST/"plan.json", plan)
    class_weights = torch.tensor(w, device=DEVICE, dtype=torch.float32)
    print("Starting VAL study", plan, flush=True)
    runs = [fit(key, cfg, train, val, class_weights) for key, cfg in TRIALS.items()]
    winner = max(runs, key=lambda r: r["history"][r["best_epoch"]-1]["val"]["mean_iou"])
    candidate = winner["history"][winner["best_epoch"]-1]
    save(DEST/"candidate.json", dict(scope="VAL only", trial=winner["trial"], config=winner["config"],
         checkpoint=winner["checkpoint"], sha256=winner["sha256"], selected=candidate,
         change_pp=100*(candidate["val"]["mean_iou"]-plan["baseline_val"]), frozen=now()))


if __name__ == "__main__":
    run()
