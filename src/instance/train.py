"""Fine-tune Mask R-CNN on TRAIN with one learning rate; score VAL AP every epoch.

python -m src.instance.train --lr 0.0025            # full run (10 epochs)
python -m src.instance.train --lr 0.0025 --resume   # continue after an interruption
python -m src.instance.train --lr 0.0025 --smoke    # 2 short epochs on 8/16 images: wiring only

Protocol (same for every learning rate):
* SGD, momentum 0.9, weight decay 1e-4, batch 2, seed 42.
* Linear warm-up from 0.1% of the LR over the first 500 iterations, then a
  CONSTANT LR. A constant LR means the checkpoint after epoch e is exactly
  what an e-epoch run would produce, so choosing "epochs on VAL" is just
  choosing the best epoch.
* After every epoch: VAL box/mask AP. The best checkpoint (highest VAL mask AP
  averaged over IoU 0.50:0.95; ties keep the earlier epoch) is kept.
* TEST is never opened here.

Outputs: results/instance/runs/<run>/ (config, history.csv, summary, curves)
         .cache/instance/runs/<run>/ (best.pt, last.pt for resuming)
"""
import argparse
import csv
import json
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .common import CACHE, LOSSES, RESULTS, environment, seed_all, sha256, sync, to_device, write_json
from .data import PetInstanceDataset, collate
from .evaluate import run as evaluate
from .model import build_model, count_parameters


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--min-size", type=int, default=800)
    p.add_argument("--warmup-iters", type=int, default=500)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="tiny wiring check, never an experiment")
    p.add_argument("--stop-after", type=int, help="testing only: stop after this epoch, as if interrupted")
    return p.parse_args()


def plot(history, path, title):
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for k in LOSSES:
        ax[0].plot(epochs, [h[k] for h in history], marker="o", label=k)
    ax[0].set_title("TRAIN losses (mean per epoch)"); ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
    ax[1].plot(epochs, [h["total_loss"] for h in history], marker="o", color="k")
    ax[1].set_title("TRAIN total loss")
    for k in ("mask_ap", "mask_ap50", "box_ap", "box_ap50"):
        ax[2].plot(epochs, [h["val_" + k] for h in history], marker="o", label=k)
    ax[2].set_title("VAL AP"); ax[2].legend(fontsize=8)
    for a in ax:
        a.set_xlabel("epoch")
    fig.suptitle(title, weight="bold"); fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def main():
    args = parse()
    name = f"lr_{args.lr:g}" + ("_smoke" if args.smoke else "")
    out, ckpt_dir = RESULTS / "runs" / name, CACHE / "runs" / name
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    if (out / "history.csv").exists() and not args.resume:
        raise SystemExit(f"{out} already exists. Use --resume to continue it, or delete it to restart.")
    if args.smoke:
        args.epochs, args.warmup_iters = 2, 4

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available: install the CUDA build of PyTorch first.")
    device = torch.device("cuda")
    seed_all(args.seed)

    train_set = PetInstanceDataset("train", train=True)
    val_set = PetInstanceDataset("val")
    if args.smoke:
        train_set = torch.utils.data.Subset(train_set, range(8))
    val_limit = 16 if args.smoke else None
    gen = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=args.workers,
        generator=gen, persistent_workers=args.workers > 0, pin_memory=True)

    model = build_model(min_size=args.min_size).to(device)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                          lr=args.lr, momentum=0.9, weight_decay=1e-4)
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.001, total_iters=args.warmup_iters)

    history, start_epoch, best_ap = [], 1, -math.inf
    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=False)  # RNG states must stay on CPU
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
        warmup.load_state_dict(state["scheduler"]); gen.set_state(state["loader_generator"])
        torch.set_rng_state(state["torch_rng"]); torch.cuda.set_rng_state(state["cuda_rng"])
        history, start_epoch, best_ap = state["history"], state["epoch"] + 1, state["best_ap"]
        print(f"Resuming {name} after epoch {state['epoch']}", flush=True)

    config = dict(run=name, args=vars(args), optimizer="SGD momentum 0.9, weight decay 1e-4",
                  schedule=f"linear warm-up over {args.warmup_iters} iterations from 0.1%, then constant",
                  selection="highest VAL mask AP@[0.50:0.95]; ties keep the earlier epoch",
                  augmentation="horizontal flip p=0.5 (photo, mask, box together); TRAIN only",
                  target="pet = trimap 1; background 2 and border 3 = non-pet; empty-trimap images excluded",
                  resolution=f"original photos; model resizes short side to {args.min_size} (long side <= 1333)",
                  train_images=len(train_set), val_images=len(val_set),
                  excluded_train=getattr(train_set, "excluded", None), excluded_val=val_set.excluded,
                  parameters=count_parameters(model), environment=environment())
    out.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        sums, n_batches = {k: 0.0 for k in LOSSES}, 0
        sync(); t0 = time.perf_counter()
        for images, targets in loader:
            images, targets = to_device(images, targets, device)
            losses = model(images, targets)
            total = sum(losses.values())
            if not torch.isfinite(total):
                raise FloatingPointError(f"Non-finite loss in epoch {epoch}: "
                                         f"{ {k: v.item() for k, v in losses.items()} }")
            opt.zero_grad(set_to_none=True); total.backward(); opt.step()
            if warmup.last_epoch < args.warmup_iters:
                warmup.step()
            for k in LOSSES:
                sums[k] += losses[k].item()
            n_batches += 1
            if n_batches % 100 == 0:
                print(f"epoch {epoch} iter {n_batches}/{len(loader)} loss {total.item():.3f}", flush=True)
        sync(); train_s = time.perf_counter() - t0

        val = evaluate(model, val_set, device, limit=val_limit)
        row = dict(epoch=epoch, lr_end=opt.param_groups[0]["lr"], train_seconds=train_s,
                   **{k: sums[k] / n_batches for k in LOSSES},
                   total_loss=sum(sums.values()) / n_batches,
                   **{"val_" + k: val[k] for k in ("box_ap", "box_ap50", "mask_ap", "mask_ap50")},
                   val_ms_per_image=val["ms_per_image"], val_images_scored=val["images_scored"])
        improved = row["val_mask_ap"] > best_ap
        row["best_so_far"] = improved
        history.append(row)
        if improved:
            best_ap = row["val_mask_ap"]
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "lr": args.lr,
                        "min_size": args.min_size, "val": val}, best_path)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": warmup.state_dict(), "loader_generator": gen.get_state(),
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                    "history": history, "epoch": epoch, "best_ap": best_ap}, last_path)

        with (out / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader(); writer.writerows(history)
        plot(history, out / "curves.png", f"Mask R-CNN {name}")
        print(f"epoch {epoch}: train {train_s/60:.1f} min, loss {row['total_loss']:.3f}, "
              f"VAL mask AP {row['val_mask_ap']:.4f} box AP {row['val_box_ap']:.4f}"
              + ("  <- best" if improved else ""), flush=True)
        if args.stop_after == epoch:
            print("Stopped early on purpose (--stop-after); continue with --resume.")
            return

    best = max(history, key=lambda h: (h["val_mask_ap"], -h["epoch"]))
    write_json(out / "summary.json", dict(
        run=name, lr=args.lr, epochs_run=len(history), best_epoch=best["epoch"], best=best,
        total_train_seconds=sum(h["train_seconds"] for h in history),
        best_checkpoint=str(best_path), best_checkpoint_sha256=sha256(best_path),
        smoke=args.smoke))
    print(json.dumps({"best_epoch": best["epoch"], "val_mask_ap": best["val_mask_ap"]}))


if __name__ == "__main__":
    main()
