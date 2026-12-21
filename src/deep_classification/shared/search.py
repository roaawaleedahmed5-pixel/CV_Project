"""TRAIN/VAL search with per-trial evidence and deterministic winner selection."""

from dataclasses import replace
from itertools import product
import random
from pathlib import Path

from .config import TrainingConfig
from .trainer import train_model
from .utils import save_csv, save_json, seed_everything


INITIAL_GRID = (
    (1e-4, 1e-2, "last_stage"),
    (1e-4, 1e-2, "full"),
    (1e-4, 1e-3, "last_stage"),
    (1e-4, 1e-3, "full"),
    (3e-5, 1e-2, "last_stage"),
    (3e-5, 1e-2, "full"),
    (3e-5, 1e-3, "last_stage"),
    (3e-5, 1e-3, "full"),
)
RESULT_COLUMNS = ["trial_id", "lr", "weight_decay", "freeze_mode", "batch_size",
                  "best_epoch", "best_val_accuracy", "training_duration_seconds",
                  "completion_status", "checkpoint_path"]


def run_initial_search(model_factory, loader_factory, base_config: TrainingConfig,
                       grid=INITIAL_GRID) -> dict:
    """Each factory accepts a TrainingConfig; loaders must contain TRAIN and VAL only."""
    if not 1 <= len(grid) <= 8:
        raise ValueError("Initial search must contain between one and eight trials")
    candidates = [replace(base_config.hyperparameters, lr=lr, weight_decay=wd, freeze_mode=mode)
                  for lr, wd, mode in grid]
    return _run_search(model_factory, loader_factory, base_config, candidates, RESULT_COLUMNS)


TUNING_SEED = 42
TUNING_TRIALS = 12
TUNING_SPACE = {
    "lr": (3e-5, 6e-5, 1e-4, 1.5e-4, 2e-4),
    "weight_decay": (1e-3, 3e-3, 1e-2, 3e-2),
    "dropout": (0.0, 0.1, 0.2),
    "label_smoothing": (0.0, 0.05, 0.1),
    "augmentation_strength": (0.75, 1.0, 1.25),
}


def tuning_candidates(hyperparameters):
    """Sample unique combinations near the initial winner and fix the full trial plan."""
    fields = tuple(TUNING_SPACE)
    options = list(product(*TUNING_SPACE.values()))
    baseline = (1e-4, 1e-2, 0.0, 0.0, 1.0)
    options.remove(baseline)
    sampled = random.Random(TUNING_SEED).sample(options, TUNING_TRIALS)
    candidates = [replace(hyperparameters, freeze_mode="full", batch_size=32,
                          **dict(zip(fields, values))) for values in sampled]
    if any(len({getattr(h, field) for h in candidates}) < 2 for field in fields):
        raise ValueError("The planned trials must vary all five tuning settings")
    return candidates


def run_winner_search(model_factory, loader_factory, base_config):
    candidates = tuning_candidates(base_config.hyperparameters)
    fields = [*RESULT_COLUMNS, "dropout", "label_smoothing", "augmentation_strength"]
    return _run_search(model_factory, loader_factory, base_config, candidates, fields,
                       plan={"sampling_seed": TUNING_SEED, "space": TUNING_SPACE,
                             "excluded_initial_winner": {
                                 "lr": 1e-4, "weight_decay": 1e-2, "dropout": 0.0,
                                 "label_smoothing": 0.0, "augmentation_strength": 1.0,
                             }})


def _run_search(model_factory, loader_factory, base_config, candidates, columns, plan=None):
    root = Path(base_config.output_dir)
    root.mkdir(parents=True, exist_ok=False)
    trial_configs = [
        replace(base_config, trial_id=f"trial_{index:02d}",
                output_dir=root / f"trial_{index:02d}", hyperparameters=h)
        for index, h in enumerate(candidates, 1)
    ]
    if plan is not None:
        save_json(root / "trial_plan.json", {**plan, "trials": [c.as_dict() for c in trial_configs]})

    rows = []
    winner = None
    for config in trial_configs:
        trial_id = config.trial_id
        settings = config.as_dict()["hyperparameters"]
        row = {"trial_id": trial_id, **{k: v for k, v in settings.items() if k in columns}}
        seed_everything(config.protocol.seed)
        try:
            train_loader, val_loader = loader_factory(config)
            model = model_factory(config)
            summary = train_model(model, train_loader, val_loader, config)
        except KeyboardInterrupt:
            config.output_dir.mkdir(parents=True, exist_ok=True)
            save_json(config.output_dir / "config.json", config.as_dict())
            save_json(config.output_dir / "summary.json", {"model": config.model_name,
                      "trial_id": trial_id, "completion_status": "interrupted"})
            rows.append({**row, "best_epoch": None, "best_val_accuracy": None,
                         "training_duration_seconds": None, "completion_status": "interrupted",
                         "checkpoint_path": None})
            save_csv(root / "search_results.csv", rows, columns)
            raise
        except Exception as error:
            config.output_dir.mkdir(parents=True, exist_ok=True)
            save_json(config.output_dir / "config.json", config.as_dict())
            summary = {"model": config.model_name, "trial_id": trial_id,
                       "completion_status": "failed", "error": f"{type(error).__name__}: {error}"}
            save_json(config.output_dir / "summary.json", summary)
        row = {**row, "best_epoch": summary.get("best_epoch"),
               "best_val_accuracy": summary.get("best_val_accuracy"),
               "training_duration_seconds": summary.get("training_duration_seconds"),
               "completion_status": summary["completion_status"],
               "checkpoint_path": summary.get("checkpoint_path")}
        rows.append(row)
        save_csv(root / "search_results.csv", rows, columns)
        if summary["completion_status"] == "completed" and (winner is None or
                summary["best_val_accuracy"] > winner["best_val_accuracy"]):
            winner = {"trial_id": trial_id, "config": config.as_dict(),
                      "best_val_accuracy": summary["best_val_accuracy"],
                      "checkpoint_path": summary["checkpoint_path"]}
            save_json(root / "best_trial.json", winner)
    return {"trials": rows, "winner": winner}
