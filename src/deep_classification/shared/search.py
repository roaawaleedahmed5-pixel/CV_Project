"""Initial eight-trial VAL search, reusable with any classifier factory."""

from dataclasses import replace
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
# Full-data, last-stage fine-tuning that fits a roughly five-hour CPU budget.
# Keep weight decay fixed so the two trials compare learning rates.
LAPTOP_GRID = (
    (1e-4, 1e-2, "last_stage"),
    (3e-5, 1e-2, "last_stage"),
)
RESULT_COLUMNS = ["trial_id", "lr", "weight_decay", "freeze_mode", "batch_size",
                  "best_epoch", "best_val_accuracy", "training_duration_seconds",
                  "completion_status", "checkpoint_path"]


def run_initial_search(model_factory, loader_factory, base_config: TrainingConfig,
                       grid=INITIAL_GRID) -> dict:
    """Each factory accepts a TrainingConfig; loaders must contain TRAIN and VAL only."""
    if not 1 <= len(grid) <= 8:
        raise ValueError("Initial search must contain between one and eight trials")
    root = Path(base_config.output_dir)
    if root.exists():
        raise FileExistsError(f"Search output already exists: {root}")
    root.mkdir(parents=True)
    rows = []
    winner = None
    for index, (lr, weight_decay, freeze_mode) in enumerate(grid, 1):
        trial_id = f"trial_{index:02d}"
        config = replace(base_config, trial_id=trial_id, output_dir=root / trial_id,
                         hyperparameters=replace(base_config.hyperparameters, lr=lr,
                                                 weight_decay=weight_decay, freeze_mode=freeze_mode))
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
            rows.append({"trial_id": trial_id, "lr": lr, "weight_decay": weight_decay,
                         "freeze_mode": freeze_mode, "batch_size": config.hyperparameters.batch_size,
                         "best_epoch": None, "best_val_accuracy": None,
                         "training_duration_seconds": None, "completion_status": "interrupted",
                         "checkpoint_path": None})
            save_csv(root / "search_results.csv", rows, RESULT_COLUMNS)
            raise
        except Exception as error:
            config.output_dir.mkdir(parents=True, exist_ok=True)
            save_json(config.output_dir / "config.json", config.as_dict())
            summary = {"model": config.model_name, "trial_id": trial_id,
                       "completion_status": "failed", "error": f"{type(error).__name__}: {error}"}
            save_json(config.output_dir / "summary.json", summary)
        row = {"trial_id": trial_id, "lr": lr, "weight_decay": weight_decay,
               "freeze_mode": freeze_mode, "batch_size": config.hyperparameters.batch_size,
               "best_epoch": summary.get("best_epoch"),
               "best_val_accuracy": summary.get("best_val_accuracy"),
               "training_duration_seconds": summary.get("training_duration_seconds"),
               "completion_status": summary["completion_status"],
               "checkpoint_path": summary.get("checkpoint_path")}
        rows.append(row)
        save_csv(root / "search_results.csv", rows, RESULT_COLUMNS)
        if summary["completion_status"] == "completed" and (winner is None or
                summary["best_val_accuracy"] > winner["best_val_accuracy"]):
            winner = {"trial_id": trial_id, "config": config.as_dict(),
                      "best_val_accuracy": summary["best_val_accuracy"],
                      "checkpoint_path": summary["checkpoint_path"]}
            save_json(root / "best_trial.json", winner)
    return {"trials": rows, "winner": winner}
