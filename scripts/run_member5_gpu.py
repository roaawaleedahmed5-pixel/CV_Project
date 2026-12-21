"""Run Member 5's ConvNeXt-Tiny smoke check and GPU search from a repo checkout."""

import argparse
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZIP_DEFLATED, ZipFile


def prepare_data(project, raw):
    manifests = project / "data/manifests"
    splits = []
    for split, count in (("train", 2944), ("val", 736)):
        with (manifests / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
            paths = {row["image_relative_path"] for row in csv.DictReader(stream)}
        if len(paths) != count:
            raise ValueError(f"Expected {count} distinct {split.upper()} image paths")
        splits.append(paths)
    if not splits[0].isdisjoint(splits[1]):
        raise ValueError("TRAIN and VAL overlap")
    missing = sorted(name for name in splits[0] | splits[1] if not (raw / name).is_file())
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} TRAIN/VAL images missing under {raw}. First: {missing[0]}. "
            "Run from the team repository or pass --raw-root to the directory containing images/."
        )
    print("Data verified: 2,944 TRAIN images and 736 VAL images.", flush=True)


def show_epochs(grid, seen):
    for history in sorted(grid.glob("trial_*/history.csv")):
        try:
            with history.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        except PermissionError:
            # On Windows the trainer can briefly hold the file during replacement.
            continue
        for row in rows:
            marker = (history.parent.name, row.get("epoch"))
            if marker in seen or not row.get("epoch_duration_seconds"):
                continue
            seen.add(marker)
            print(
                f"{marker[0]} epoch {marker[1]} | VAL {float(row['val_accuracy']):.2%} | "
                f"{float(row['epoch_duration_seconds']):.1f} s", flush=True,
            )


def verify_smoke(project, raw, smoke_dir, torch):
    from src.deep_classification.models.convnext_tiny import build_convnext_tiny
    from src.deep_classification.shared.data import PetClassificationDataset
    from src.deep_classification.shared.transforms import val_transform

    summary = json.loads((smoke_dir / "summary.json").read_text(encoding="utf-8"))
    if not (summary["device"].startswith("cuda") and summary["precision_used"] == "cuda_amp"
            and summary["completed_epochs"] == 1 and math.isfinite(summary["best_val_loss"])):
        raise RuntimeError("GPU smoke training did not complete as expected")
    saved = torch.load(smoke_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model = build_convnext_tiny(saved["num_classes"], saved["freeze_mode"], saved["dropout"],
                                pretrained=False)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.to("cuda").eval()
    validation = PetClassificationDataset("val", raw, project / "data/manifests",
                                          val_transform(224), limit=4)
    loader = torch.utils.data.DataLoader(validation, batch_size=2)
    correct = 0
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
        for images, labels in loader:
            logits = model(images.to("cuda"))
            if logits.shape != (len(labels), 37) or not torch.isfinite(logits).all():
                raise RuntimeError("The reloaded checkpoint did not produce finite breed scores")
            correct += (logits.argmax(dim=1).cpu() == labels).sum().item()
    if correct / len(validation) != summary["best_val_accuracy"]:
        raise RuntimeError("The reloaded checkpoint did not reproduce smoke validation accuracy")
    print("GPU smoke passed. The reloaded checkpoint reproduced its VAL accuracy.", flush=True)


def archive_results(output, search_name="initial_search", count=8):
    grid = output / search_name
    with (grid / "search_results.csv").open(encoding="utf-8", newline="") as stream:
        trials = list(csv.DictReader(stream))
    expected = {f"trial_{index:02d}" for index in range(1, count + 1)}
    completed = {row["trial_id"] for row in trials if row["completion_status"] == "completed"}
    if len(trials) != count or completed != expected:
        missing = ", ".join(sorted(expected - completed))
        raise RuntimeError(f"Incomplete trials: {missing}. See {grid / 'search_results.csv'}")
    winner = json.loads((grid / "best_trial.json").read_text(encoding="utf-8"))
    trial_id = winner["trial_id"]
    if trial_id not in completed:
        raise RuntimeError("Selected trial was not in the completed grid")
    best_model = grid / trial_id / "best_model.pt"
    if not best_model.is_file():
        raise FileNotFoundError(best_model)

    archive = output.with_suffix(".zip")
    partial = archive.with_suffix(".zip.part")
    with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=1) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file() and (path.suffix in {".json", ".csv", ".log"} or path == best_model):
                bundle.write(path, path.relative_to(output).as_posix())
    partial.replace(archive)
    print(f"Best VAL trial: {trial_id} ({winner['best_val_accuracy']:.2%}).", flush=True)
    print(f"Return this file to Member 5: {archive}", flush=True)


@contextmanager
def project_source():
    entrypoint = Path(__file__).resolve()
    if entrypoint.is_file():
        yield entrypoint.parents[1]
        return

    with TemporaryDirectory(prefix="member5_convnext_") as temp:
        project = Path(temp)
        with ZipFile(sys.argv[0]) as package:
            for member in package.namelist():
                if member != "__main__.py":
                    package.extract(member, project)
        yield project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path,
                        default=Path(os.environ.get("PET_RAW_ROOT", "data/raw")))
    parser.add_argument("--output-root", type=Path,
                        default=Path("results/deep_classification/convnext_tiny"))
    parser.add_argument("--tune", action="store_true", help="run the winner-only ConvNeXt random search")
    args = parser.parse_args()

    try:
        import torch
        import torchvision
    except ImportError as error:
        raise RuntimeError("Run this with the CUDA Python environment used for ResNet-50.") from error
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the same GPU Python environment as ResNet-50.")

    gpu = torch.cuda.get_device_properties(0)
    print(f"CUDA device: {gpu.name} ({gpu.total_memory / 2**30:.1f} GiB)", flush=True)
    raw = args.raw_root.resolve()
    search_name, count = ("winner_search", 12) if args.tune else ("initial_search", 8)
    prefix = "tune" if args.tune else "run"
    stamp = datetime.now(timezone.utc).strftime(f"{prefix}_%Y%m%d_%H%M%S")
    output = args.output_root.resolve() / stamp

    with project_source() as project:
        prepare_data(project, raw)
        output.mkdir(parents=True)
        (output / "runtime.json").write_text(json.dumps({
            "device": gpu.name,
            "total_memory_bytes": gpu.total_memory,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "cuda": torch.version.cuda,
        }, indent=2), encoding="utf-8")
        print(f"Run output: {output}", flush=True)

        command = [sys.executable, "-u", "-m", "src.deep_classification.models.convnext_tiny",
                   "--require-cuda", "--raw-root", str(raw), "--output-root", str(output)]
        subprocess.run(command + ["--tuning-smoke" if args.tune else "--smoke"], cwd=project, check=True)
        sys.path.insert(0, str(project))
        verify_smoke(project, raw, output / "smoke", torch)
        torch.cuda.empty_cache()

        # Use the team's existing search entry point and report epochs from its history files.
        print(f"Starting {count} TRAIN/VAL trials at batch size 32.", flush=True)
        log = output / ("tuning.log" if args.tune else "grid.log")
        seen = set()
        with log.open("w", encoding="utf-8") as stream:
            with subprocess.Popen(command + ["--tune" if args.tune else "--grid"], cwd=project, stdout=stream,
                                  stderr=subprocess.STDOUT) as runner:
                try:
                    while runner.poll() is None:
                        show_epochs(output / search_name, seen)
                        time.sleep(5)
                    show_epochs(output / search_name, seen)
                except BaseException:
                    runner.terminate()
                    raise
        if runner.returncode:
            raise RuntimeError(f"Grid stopped with exit code {runner.returncode}. See {log}")
        archive_results(output, search_name, count)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from error
