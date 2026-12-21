"""ONE official TEST evaluation of the frozen VAL choice. Refuses to run twice.

python -m src.instance.final_test

* Loads .cache/instance/selected.pt and checks its SHA-256 against selected.json.
* TEST box/mask AP (empty-trimap images excluded by the pre-registered rule).
* Exports one <image_id>.npz per TEST image (all 3,669, including empty-trimap
  ones) to .cache/instance/test_export/ for Member 2's paired comparison:
  detections with score >= 0.5, probability masks at original photo size.
* Writes results/instance/test.json and appends the TEST row to table_2_3.csv.
"""
import csv
import json

import torch

from .common import CACHE, RESULTS, environment, sha256, write_json
from .data import PET, PetInstanceDataset, read_trimap
from .evaluate import run as evaluate
from .model import build_model

EXPORT = CACHE / "test_export"


def main():
    if (RESULTS / "test.json").exists():
        raise SystemExit("TEST was already evaluated once. It must not be repeated.")
    selected = json.loads((RESULTS / "selected.json").read_text())
    ckpt = CACHE / "selected.pt"
    if sha256(ckpt) != selected["checkpoint_sha256"]:
        raise SystemExit("selected.pt does not match the frozen selection")
    if EXPORT.exists() and any(EXPORT.iterdir()):
        raise SystemExit(f"{EXPORT} is not empty: an earlier TEST attempt exists. Investigate first.")

    device = torch.device("cuda")
    saved = torch.load(ckpt, map_location=device, weights_only=True)
    model = build_model(pretrained=False, min_size=saved["min_size"]).to(device)
    model.load_state_dict(saved["state_dict"])

    test_set = PetInstanceDataset("test", drop_empty=False)  # predict + export every TEST image
    empty = [r["image_id"] for r in test_set.records
             if not (read_trimap(test_set.raw_root / r["trimap_relative_path"]) == PET).any()]
    result = evaluate(model, test_set, device, export_dir=EXPORT, export_score_floor=0.5)
    exported = len(list(EXPORT.glob("*.npz")))
    if exported != len(test_set):
        raise RuntimeError(f"Exported {exported} files for {len(test_set)} TEST images")

    roi = model.roi_heads
    record = dict(
        selected=selected["selected"], checkpoint_sha256=selected["checkpoint_sha256"],
        test=result, test_images=len(test_set), excluded_from_ap_empty_trimap=empty,
        export_dir=str(EXPORT), export_score_floor=0.5,
        inference_settings=dict(nms_iou=roi.nms_thresh, score_thresh=roi.score_thresh,
                                detections_per_image=roi.detections_per_img,
                                min_size=saved["min_size"], max_size=1333),
        environment=environment())
    write_json(RESULTS / "test.json", record)

    with (RESULTS / "table_2_3.csv").open() as f:
        rows = list(csv.DictReader(f))
    chosen = next(r for r in rows if r["chosen"] == "True")
    rows.append(dict(chosen, split="TEST", box_ap50=result["box_ap50"], box_ap=result["box_ap"],
                     mask_ap50=result["mask_ap50"], mask_ap=result["mask_ap"],
                     ms_per_image=result["ms_per_image"]))
    with (RESULTS / "table_2_3.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(record["test"], indent=2))


if __name__ == "__main__":
    main()
