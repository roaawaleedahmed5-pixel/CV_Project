"""Run the smoke check, then two independent VAL sweeps. TEST is a separate entry point."""
import argparse
import json
import platform
import time
from datetime import datetime, timezone

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import torchvision

from .data import CACHE, OUT, COLORS, MANIFEST, rows, digest, save
from .model import UNet
from .metrics import confusion, scores

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
BATCH = 16
SEED = 42
RATES = [0.0003, 0.001]
EPOCHS = 5


def now():
    return datetime.now(timezone.utc).isoformat()


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8-sig"))


def load(split, limit=None):
    path = CACHE / f"{split}.npy"
    checks = read("data_checks.json")[split]
    if (digest(path) != checks["sha256"] or
            digest(MANIFEST / f"{split}.csv") != checks["manifest_sha256"]):
        raise ValueError("Rebuild cache from verified inputs")
    raw = np.load(path, mmap_mode="c")
    if len(raw) != len(rows(split)):
        raise ValueError("Incomplete cache")
    if limit:
        raw = raw[np.linspace(0, len(raw)-1, limit, dtype=int)]
    return torch.from_numpy(raw).to(DEVICE)


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def build(pretrained, depth=18, full_res=False):
    return UNet(pretrained, depth, full_res).to(device=DEVICE, memory_format=torch.channels_last)


def restore(path, depth=18, full_res=False):
    model = build(False, depth, full_res)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def epoch(model, data, optimizer=None, *, class_weights=None, augment=None):
    training = optimizer is not None
    model.train(training)
    n = len(data)
    mean = torch.tensor([.485, .456, .406], device=DEVICE)
    std = torch.tensor([.229, .224, .225], device=DEVICE)
    cm = np.zeros((3, 3), np.int64)
    loss_sum = torch.zeros((), device=DEVICE)
    predictions = []
    inference = 0.
    sync()
    start = time.perf_counter()
    if training:
        order = torch.randperm(n, device=DEVICE)
    with torch.set_grad_enabled(training):
        for i in range(0, n, BATCH):
            if training:
                batch = data.index_select(0, order[i:i+BATCH])
                flip = torch.rand(len(batch), 1, 1, 1, device=DEVICE) < .5
                batch = torch.where(flip, batch.flip(2), batch)
                if augment is not None:
                    batch = augment(batch)
                optimizer.zero_grad(set_to_none=True)
            else:
                batch = data[i:i+BATCH]
                sync()
                tick = time.perf_counter()
            x = ((batch[..., :3].float()/255 - mean)/std).permute(0, 3, 1, 2)
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=AMP):
                logits = model(x)
            if logits.shape != (len(batch), 3, 256, 256):
                raise ValueError(logits.shape)
            pred = logits.detach().argmax(1).byte()
            if not training:
                sync()
                inference += time.perf_counter() - tick
            y = batch[..., 3].long()
            loss = F.cross_entropy(logits.float(), y, weight=class_weights)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach() * len(batch)
            p = pred.cpu().numpy()
            cm += confusion(batch[..., 3].cpu().numpy(), p)
            if not training:
                predictions.append(p)
    sync()
    elapsed = time.perf_counter() - start
    loss = loss_sum.item()/n
    if not np.isfinite(loss):
        raise FloatingPointError(loss)
    result = dict(n=n, loss=loss, seconds=elapsed, confusion=cm.tolist(), **scores(cm))
    if not training:
        result.update(inference_s=inference, ms_per_image=1000*inference/n)
    return result, None if training else np.concatenate(predictions)


def run(smoke=False):
    torch.set_num_threads(4)
    if (OUT / "selected.json").exists() or (OUT / "test.json").exists():
        raise FileExistsError("Choose a new PET_SEG_OUT for a new experiment")
    if not smoke and not (OUT / "smoke.json").exists():
        raise ValueError("Run --smoke first")
    train = load("train", 32 if smoke else None)
    val = load("val", 16 if smoke else None)
    history = []
    best = None
    rates = RATES[:1] if smoke else RATES
    path = OUT / "best.pt"
    if not smoke and (OUT / "history.json").exists():
        history = read("history.json")
        done, partial = divmod(len(history), EPOCHS)
        if partial or [(r["lr"], r["epoch"]) for r in history] != [
                (lr, e) for lr in RATES[:done] for e in range(1, EPOCHS+1)]:
            raise ValueError("Resume only at a completed learning rate")
        best = max(history, key=lambda r: r["val"]["mean_iou"])
        verified, _ = epoch(restore(path), val)
        if verified["confusion"] != best["val"]["confusion"]:
            raise ValueError("Recovered checkpoint fails VAL verification")
        print("Verified previous VAL counts", best["epoch"], flush=True)
        rates = RATES[done:]
    for lr in rates:
        torch.manual_seed(SEED)
        model = build(True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
        config = dict(model="U-Net ResNet-18", weights="IMAGENET1K_V1", seed=SEED,
                      trainable="all", params=sum(p.numel() for p in model.parameters()),
                      modules={k: sum(p.numel() for p in m.parameters())
                               for k, m in model.named_children()},
                      optimizer="AdamW", weight_decay=.01, batch=BATCH, lrs=RATES,
                      epochs=EPOCHS, selection="highest pooled VAL mean IoU, earliest logged tie",
                      loss="unweighted pixel cross-entropy", amp_bfloat16=AMP,
                      inputs="256 square RGB bilinear, ImageNet normalization, paired TRAIN hflip p=.5",
                      device=torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu",
                      python=platform.python_version(), system=platform.platform(),
                      torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                      cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                      started=now())
        print(config, flush=True)
        if not smoke and not history:
            save(OUT / "experiment.json", config)
        total = 0.
        for e in range(1, 2 if smoke else EPOCHS+1):
            tr, _ = epoch(model, train, opt)
            total += tr["seconds"]
            va, pred = epoch(model, val)
            row = dict(lr=lr, epoch=e, train_s=total, train=tr, val=va, ended=now())
            print(row, flush=True)
            if smoke:
                path = OUT / "smoke.pt"
                torch.save(model.state_dict(), path)
                checked, again = epoch(restore(path), val)
                np.testing.assert_array_equal(again, pred)
                a = val[0].cpu().numpy()
                Image.fromarray(np.hstack([a[..., :3], COLORS[a[..., 3]], COLORS[pred[0]]])).save(
                    OUT / "smoke_prediction.png")
                save(OUT / "smoke.json", dict(**row, output=[len(val), 3, 256, 256],
                     reloaded_predictions_equal=True, checkpoint_sha256=digest(path),
                     example=rows("val")[0]["image_id"]))
                return
            history.append(row)
            if best is None or va["mean_iou"] > best["val"]["mean_iou"]:
                path = OUT / "best.pt"
                torch.save(model.state_dict(), path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                best = row
            save(OUT / "history.json", history)
        del opt, model
    save(OUT / "selected.json", dict(**best, frozen_utc=now(), checkpoint=path.name,
         sha256=digest(path), bytes=path.stat().st_size, experiment_sha256=digest(OUT/"experiment.json"),
         manifest_sha256=read("data_checks.json")["test"]["manifest_sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
