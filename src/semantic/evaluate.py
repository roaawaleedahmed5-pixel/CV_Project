"""Evaluate the locked selection once. Save both the labels and binary pet masks."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from .data import OUT, MANIFEST, rows, digest, save
from .train import epoch, load, restore, now, read


def evaluate():
    torch.set_num_threads(4)
    if (OUT / "test.json").exists():
        sys.exit("TEST already evaluated. Rebuild tables with src.semantic.report.")
    chosen = read("selected.json")
    history = read("history.json")
    cfg = read("experiment.json")
    grid = [(lr, e) for lr in cfg["lrs"] for e in range(1, cfg["epochs"] + 1)]
    best = max(history, key=lambda r: r["val"]["mean_iou"])
    if ([(r["lr"], r["epoch"]) for r in history] != grid or
            any(chosen[k] != v for k, v in best.items()) or
            chosen["experiment_sha256"] != digest(OUT / "experiment.json") or
            chosen["manifest_sha256"] != digest(MANIFEST / "test.csv") or
            chosen["sha256"] != digest(OUT / chosen["checkpoint"])):
        raise ValueError("Selection, grid, manifest or weights do not match")
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8-sig"))
    save(OUT / "before_test.json", dict(protocol=protocol, locked_utc=now(),
         selected_sha256=digest(OUT / "selected.json"), history_sha256=digest(OUT / "history.json")))
    model = restore(OUT / chosen["checkpoint"])
    data = load("test")
    test, pred = epoch(model, data)
    print(test, flush=True)
    for name in ("trimaps", "pet_masks"):
        (OUT / name).mkdir(exist_ok=True)

    def export(pair):
        record, mask = pair
        name = record["image_id"] + ".png"
        Image.fromarray(mask).save(OUT / "trimaps" / name)
        Image.fromarray((mask == 0).astype(np.uint8)*255).save(OUT / "pet_masks" / name)

    records = rows("test")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(export, zip(records, pred, strict=True)))
    save(OUT / "test.json", dict(**test, ended=now(), checkpoint_sha256=chosen["sha256"],
         test_ids_sha256=digest(MANIFEST / "test_ids.txt")))


if __name__ == "__main__":
    evaluate()
