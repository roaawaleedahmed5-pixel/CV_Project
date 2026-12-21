"""Measure peak GPU memory and speed of a few training steps per setting.

python -m src.instance.memory_probe
"""
import itertools
import json
import time
from pathlib import Path

import torch

from .data import PetInstanceDataset, collate
from .model import build_model

OUT = Path("results/instance/smoke")


def probe(data, min_size, batch, amp, steps=4):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_model(min_size=min_size).cuda().train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-3, momentum=0.9)
    scaler = torch.amp.GradScaler(enabled=amp)
    loader = torch.utils.data.DataLoader(data, batch_size=batch, shuffle=False, collate_fn=collate)
    batches = list(itertools.islice(loader, steps + 1))
    times = []
    try:
        for i, (images, targets) in enumerate(batches):
            images = [im.cuda() for im in images]
            targets = [{k: (v.cuda() if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets]
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.autocast("cuda", enabled=amp):
                loss = sum(model(images, targets).values())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            torch.cuda.synchronize()
            if i:  # step 0 is warm-up
                times.append(time.perf_counter() - t0)
        return dict(min_size=min_size, batch=batch, amp=amp, ok=True,
                    peak_mb=torch.cuda.max_memory_allocated() // 2**20,
                    s_per_image=sum(times) / len(times) / batch)
    except torch.OutOfMemoryError:
        return dict(min_size=min_size, batch=batch, amp=amp, ok=False)
    finally:
        del model, opt
        torch.cuda.empty_cache()


def main():
    data = PetInstanceDataset("train", train=True)
    results = []
    for min_size, amp, batch in itertools.product((512, 640, 800), (False, True), (1, 2, 4)):
        r = probe(data, min_size, batch, amp)
        print(r, flush=True)
        results.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "memory_probe.json").write_text(json.dumps(dict(
        gpu=torch.cuda.get_device_name(0),
        total_mb=torch.cuda.get_device_properties(0).total_memory // 2**20,
        results=results), indent=2))


if __name__ == "__main__":
    main()
