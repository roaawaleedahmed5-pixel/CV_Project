"""Compare E, F and G against D using only the existing TRAIN and VAL caches."""
import os
from pathlib import Path

import torch
from .data import OUT, digest, save
from .paired import read_json
from .round2 import DEST as PRIOR, fit, weights, LIMIT, PATIENCE, jitter, optimizer_for
from .train import AMP, DEVICE, BATCH, SEED, build, epoch, load, read, now

DEST = Path(os.environ.get("PET_SEG_ROUND3", "results/semantic_round3"))
COMMON = dict(depth=34, lr=.0001, weighted=True, augment=True)
TRIALS = {
    "E": dict(COMMON, full_res=True),
    "F": dict(COMMON, depth=50, lr=.0004, encoder_lr=.00005),
    "G": dict(COMMON, multiscale=True, border_power=.17),
}


def trial_weights(counts, cfg):
    w = weights(counts)
    if "border_power" in cfg:
        w[2] = (max(counts)/counts[2])**cfg["border_power"]
    return w.tolist()


def smoke(cfg, train, val, w):
    torch.manual_seed(SEED)
    model = build(True, cfg["depth"], cfg.get("full_res", False))
    opt, _ = optimizer_for(model, cfg)
    rng = torch.Generator(device=DEVICE).manual_seed(SEED)
    sample = torch.linspace(0, len(train)-1, BATCH, device=DEVICE).long()
    tr, _ = epoch(model, train[sample], opt, class_weights=w,
                  augment=lambda batch: jitter(batch, rng, cfg.get("multiscale", False)))
    sample = torch.linspace(0, len(val)-1, BATCH, device=DEVICE).long()
    va, pred = epoch(model, val[sample])
    return dict(train_loss=tr["loss"], val_loss=va["loss"], shape=list(pred.shape))


def main():
    torch.set_num_threads(4)
    if DEST.resolve() in (OUT.resolve(), PRIOR.resolve()):
        raise ValueError("Keep this round separate")
    if (DEST/"candidate.json").exists():
        raise FileExistsError("Already complete. Choose a new PET_SEG_ROUND3.")
    ref = read_json(PRIOR/"candidate.json")
    if ref["trial"] != "D" or digest(PRIOR/ref["checkpoint"]) != ref["sha256"]:
        raise ValueError("Expected the verified D checkpoint")
    train, val = load("train"), load("val")
    checked = read("data_checks.json")
    source = {key:checked[key]["sha256"] for key in ("train", "val")}
    if source != read_json(PRIOR/"plan.json")["source_checks"]:
        raise ValueError("Data changed since D")
    counts = checked["train"]["pixels"]
    plan = dict(scope="TRAIN/VAL only", reference=ref["sha256"], reference_val=ref["selected"]["val"],
                seed=SEED, batch=BATCH, epochs=LIMIT, patience=PATIENCE, trials=TRIALS,
                weights={k: trial_weights(counts, v) for k,v in TRIALS.items()},
                selection="highest VAL pooled mean IoU across D/E/F/G, earliest trial and epoch on ties",
                source_checks=source, optimizer="AdamW weight decay .01, cosine decay to 5% per group",
                initialization="ImageNet-1K V1 for ResNet-34, V2 for ResNet-50. Train all layers.",
                loss="Weighted TRAIN cross-entropy, ordinary VAL cross-entropy",
                transforms="As D. G uses random sampling window side 68-118% with reflection padding p=0.8",
                torch=str(torch.__version__), cuda=torch.version.cuda, bfloat16=AMP,
                device=torch.cuda.get_device_name() if DEVICE=="cuda" else DEVICE)
    if (DEST/"plan.json").exists() and read_json(DEST/"plan.json") != plan:
        raise ValueError("Existing plan differs")
    save(DEST/"plan.json", plan)
    candidates = [ref]
    for code, cfg in TRIALS.items():
        w = torch.tensor(plan["weights"][code], device=DEVICE, dtype=torch.float32)
        if not (DEST/f"{code}.json").exists():
            result = smoke(cfg, train, val, w)
            save(DEST/f"smoke_{code}.json", result)
            print(code, result, flush=True)
        run = fit(code, cfg, train, val, w, dest=DEST)
        candidates.append(dict(trial=code, config=cfg, checkpoint=run["checkpoint"],
                               sha256=run["sha256"], selected=run["history"][run["best_epoch"]-1]))
    winner = max(candidates, key=lambda r: r["selected"]["val"]["mean_iou"])
    save(DEST/"candidate.json", dict(scope="VAL only", trial=winner["trial"], config=winner["config"],
         checkpoint=winner["checkpoint"], sha256=winner["sha256"], selected=winner["selected"],
         change_pp=100*(winner["selected"]["val"]["mean_iou"]-ref["selected"]["val"]["mean_iou"]),
         frozen=now()))


if __name__ == "__main__":
    main()
