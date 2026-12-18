"""Architecture-independent supervised training and validation."""

from contextlib import nullcontext

import torch

from .config import TrainingConfig
from .utils import choose_device, now, save_checkpoint, save_csv, save_json


HISTORY_COLUMNS = ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
                   "lr", "epoch_duration_seconds"]


def _epoch(model, loader, criterion, device, optimizer=None, scaler=None, use_amp=False):
    training = optimizer is not None
    model.train(training)
    if training and hasattr(model, "set_frozen_stages_eval"):
        model.set_frozen_stages_eval()
    count = correct = 0
    loss_sum = 0.0
    with torch.enable_grad() if training else torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).long()
            if training:
                optimizer.zero_grad(set_to_none=True)
            context = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()
            with context:
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            batch_size = labels.size(0)
            count += batch_size
            loss_sum += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
    if count == 0:
        raise ValueError("TRAIN and VAL loaders must be nonempty")
    return loss_sum / count, correct / count


def train_model(model, train_loader, val_loader, config: TrainingConfig) -> dict:
    """Save per-epoch history and best VAL checkpoint; return a concise summary.

    The caller constructs a fresh model and loaders for every trial. TEST is never opened.
    """
    if len(train_loader.dataset) == 0 or len(val_loader.dataset) == 0:
        raise ValueError("TRAIN and VAL loaders must be nonempty")
    output = config.output_dir
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite a trial: {output}")
    output.mkdir(parents=True)
    device = choose_device()
    amp = device.type == "cuda" and config.protocol.precision == "cuda_amp"
    save_json(output / "config.json", {**config.as_dict(), "resolved_device": str(device),
                                          "precision_used": "cuda_amp" if amp else "full"})
    model = model.to(device)
    h, p = config.hyperparameters, config.protocol
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not params:
        raise ValueError("Model has no trainable parameters")
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=h.label_smoothing)
    optimizer = torch.optim.AdamW(params, lr=h.lr, weight_decay=h.weight_decay,
                                  betas=p.adamw_betas, eps=p.adamw_eps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=p.epochs,
                                                            eta_min=p.eta_min)
    scaler = torch.cuda.amp.GradScaler() if amp else None
    checkpoint = output / "best_model.pt"
    best_accuracy = -1.0
    best_epoch = 0
    best_val_loss = None
    stale = 0
    history = []
    start = now(device)
    for epoch in range(1, p.epochs + 1):
        epoch_start = now(device)
        lr_used = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy = _epoch(model, train_loader, criterion, device, optimizer, scaler, amp)
        val_loss, val_accuracy = _epoch(model, val_loader, criterion, device, use_amp=amp)
        scheduler.step()
        if val_accuracy > best_accuracy:
            best_accuracy, best_epoch, best_val_loss = val_accuracy, epoch, val_loss
            stale = 0
            save_checkpoint(checkpoint, {
                "state_dict": model.state_dict(), "model_name": config.model_name,
                "num_classes": p.num_classes, "freeze_mode": h.freeze_mode,
                "dropout": h.dropout, "weights": getattr(model, "weights_name", None),
                "best_epoch": epoch, "best_val_accuracy": val_accuracy,
                "config": config.as_dict(),
            })
        else:
            stale += 1
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "train_accuracy": train_accuracy, "val_loss": val_loss,
                        "val_accuracy": val_accuracy, "lr": lr_used,
                        "epoch_duration_seconds": now(device) - epoch_start})
        save_csv(output / "history.csv", history, HISTORY_COLUMNS)
        if stale >= p.patience:
            break
    duration = now(device) - start
    # Restore the selected state for callers that use the returned model.
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"])
    summary = {"model": config.model_name, "trial_id": config.trial_id,
               "best_epoch": best_epoch, "best_val_accuracy": best_accuracy,
               "best_val_loss": best_val_loss, "completed_epochs": len(history),
               "early_stopped": stale >= p.patience,
               "training_duration_seconds": duration, "checkpoint_path": str(checkpoint),
               "completion_status": "completed", "device": str(device),
               "precision_used": "cuda_amp" if amp else "full"}
    save_json(output / "summary.json", summary)
    return summary
