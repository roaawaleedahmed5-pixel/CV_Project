"""Generate ResNet-50 Milestone 2 figures from saved training results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("results/deep_classification/resnet50")
SEARCH = ROOT / "initial_search"
OUTPUT = ROOT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

results = pd.read_csv(SEARCH / "search_results.csv")

assert len(results) == 8
assert results["completion_status"].eq("completed").all()

histories = {
    trial: pd.read_csv(SEARCH / trial / "history.csv")
    for trial in results["trial_id"]
}

winner = results.loc[results["best_val_accuracy"].idxmax()]
winner_id = winner["trial_id"]

colors = plt.get_cmap("tab10")
trial_colors = {
    trial: colors(i)
    for i, trial in enumerate(results["trial_id"])
}

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.2,
})


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(
        OUTPUT / filename,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)
    print("Saved:", filename)


def label(trial):
    return trial.replace("trial_", "Trial ")


# 1. Hyperparameter comparison

fig, ax = plt.subplots(figsize=(10, 5))

accuracy = results["best_val_accuracy"] * 100

bars = ax.bar(
    [label(t) for t in results["trial_id"]],
    accuracy,
    color=[
        "#159D83" if t == winner_id else "#7597B8"
        for t in results["trial_id"]
    ]
)

ax.bar_label(bars, fmt="%.2f%%", padding=4)
ax.set_ylim(94, 96)
ax.set_ylabel("Best validation accuracy (%)")
ax.set_title("ResNet-50 Hyperparameter Search")
ax.tick_params(axis="x", rotation=25)
ax.grid(axis="x", visible=False)

save(fig, "hyperparameter_comparison.png")


# 2–5. Learning curves across all trials

def plot_all_curves(column, title, ylabel, filename, percentage=False):

    fig, ax = plt.subplots(figsize=(10, 6))

    for trial, history in histories.items():

        values = history[column]

        if percentage:
            values = values * 100

        ax.plot(
            history["epoch"],
            values,
            marker="o",
            markersize=3,
            linewidth=2.8 if trial == winner_id else 1.5,
            alpha=1.0 if trial == winner_id else 0.75,
            color=trial_colors[trial],
            label=label(trial)
        )

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(1, 13))
    ax.legend(ncol=2)

    save(fig, filename)


plot_all_curves(
    "train_accuracy",
    "Training Accuracy Across All Trials",
    "Training accuracy (%)",
    "training_accuracy_curves.png",
    percentage=True
)

plot_all_curves(
    "val_accuracy",
    "Validation Accuracy Across All Trials",
    "Validation accuracy (%)",
    "validation_accuracy_curves.png",
    percentage=True
)

plot_all_curves(
    "train_loss",
    "Training Loss Across All Trials",
    "Cross-entropy loss",
    "training_loss_curves.png"
)

plot_all_curves(
    "val_loss",
    "Validation Loss Across All Trials",
    "Cross-entropy loss",
    "validation_loss_curves.png"
)


# 6. Winning trial learning curves

history = histories[winner_id]
best_epoch = int(winner["best_epoch"])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(
    history["epoch"],
    history["train_accuracy"] * 100,
    marker="o",
    label="Training"
)

axes[0].plot(
    history["epoch"],
    history["val_accuracy"] * 100,
    marker="o",
    label="Validation"
)

axes[0].set_title("Accuracy")
axes[0].set_ylabel("Accuracy (%)")

axes[1].plot(
    history["epoch"],
    history["train_loss"],
    marker="o",
    label="Training"
)

axes[1].plot(
    history["epoch"],
    history["val_loss"],
    marker="o",
    label="Validation"
)

axes[1].set_title("Cross-entropy Loss")
axes[1].set_ylabel("Loss")

for ax in axes:
    ax.axvline(
        best_epoch,
        color="#159D83",
        linestyle="--",
        label=f"Selected epoch: {best_epoch}"
    )
    ax.set_xlabel("Epoch")
    ax.set_xticks(range(1, 13))
    ax.legend()

fig.suptitle(
    f"Winning ResNet-50 Configuration — {label(winner_id)}",
    fontsize=16
)

save(fig, "best_trial_learning_curves.png")


# 7. Training time comparison

fig, ax = plt.subplots(figsize=(10, 5))

minutes = results["training_duration_seconds"] / 60

bars = ax.bar(
    [label(t) for t in results["trial_id"]],
    minutes,
    color=[
        "#159D83" if mode == "last_stage" else "#D18B47"
        for mode in results["freeze_mode"]
    ]
)

ax.bar_label(bars, fmt="%.2f", padding=4)
ax.set_title("Training Duration Across Trials")
ax.set_ylabel("Training time (minutes)")
ax.set_ylim(0, max(minutes) * 1.18)
ax.tick_params(axis="x", rotation=25)
ax.grid(axis="x", visible=False)

from matplotlib.patches import Patch

ax.legend(handles=[
    Patch(color="#159D83", label="Last-stage fine-tuning"),
    Patch(color="#D18B47", label="Full fine-tuning")
])

save(fig, "training_time_comparison.png")


# 8. Individual hyperparameter effects

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

parameters = [
    ("lr", "Learning Rate"),
    ("weight_decay", "Weight Decay"),
    ("freeze_mode", "Fine-tuning Strategy"),
]

for ax, (column, title) in zip(axes, parameters):

    grouped = (
        results.groupby(column)["best_val_accuracy"]
        .mean() * 100
    )

    labels = [
        str(value).replace("last_stage", "Last stage")
        .replace("full", "Full")
        for value in grouped.index
    ]

    bars = ax.bar(
        labels,
        grouped.values,
        color=["#7597B8", "#159D83"]
    )

    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set_ylim(94, 96)
    ax.set_title(title)
    ax.set_ylabel("Mean best VAL accuracy (%)")
    ax.grid(axis="x", visible=False)

fig.suptitle("Individual Hyperparameter Effects", fontsize=16)

save(fig, "hyperparameter_effects.png")


# 9. Learning rate schedule

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    history["epoch"],
    history["lr"],
    marker="o",
    linewidth=2,
    color="#159D83"
)

ax.set_title("Cosine Annealing Learning Rate Schedule")
ax.set_xlabel("Epoch")
ax.set_ylabel("Learning rate")
ax.set_xticks(range(1, 13))
ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

save(fig, "learning_rate_schedule.png")


print()
print("All nine figures generated successfully.")
print("Winning trial:", winner_id)
print("Output directory:", OUTPUT)