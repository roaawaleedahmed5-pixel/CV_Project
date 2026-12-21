# Mask R-CNN training run on Member 2's laptop: instructions for an AI assistant

You are helping run **Member 3's (Ainour's) Mask R-CNN experiments** for the team's CSE480 Milestone 2 project (Oxford-IIIT Pet). This laptop belongs to Member 2, who trained the team's U-Net. It probably already has the repository, the dataset and a CUDA PyTorch environment. **Reuse what exists. Install or download only what is missing.**

The code is finished and tested on branch `milestone2/member3-maskrcnn`. Your job: set up, verify, train the two runs, push the results, then stop. **Selection and TEST are Ainour's decisions**: run them only when she sends the command. **Do not redesign, tune or "improve" anything.** All experimental decisions were fixed in advance. Changing them would invalidate the experiment.

## Hard rules

1. **Do not edit any file under `src/` or `tests/`.** If a command fails, stop, show the full error, and help send it to Ainour.
2. **Do not change any setting**: learning rates, epochs, batch size, image size, seed, workers. Use only the commands below. Out of memory → report it; never lower the batch size.
3. **Never run `python -m src.instance.select` or `python -m src.instance.final_test` unless Ainour sends that command** (steps 10 and 11). TEST may be evaluated only once in the whole project.
4. **Do not delete** anything under `results/instance/` or `.cache/instance/`.
5. **Git:** work only on `milestone2/member3-maskrcnn`. Commit only files under `results/instance/`. Never commit or push to `main`, never force-push, never merge. **Do not disturb Member 2's own work**: leave her existing branches, worktrees and uncommitted changes untouched (use a separate worktree, step 1).
6. Keep the dataset and Python environment **outside OneDrive** (sync locks files during training).

## 1. Get the branch in a separate worktree

Find Member 2's existing clone of `https://github.com/roaawaleedahmed5-pixel/CV_Project` (for example under `Documents`). From inside it:

```powershell
git fetch origin
git worktree add ..\CV-Member3 milestone2/member3-maskrcnn
cd ..\CV-Member3
git log --oneline -1
```

If no clone exists, clone instead: `git clone --branch milestone2/member3-maskrcnn https://github.com/roaawaleedahmed5-pixel/CV_Project.git CV-Member3`. All later commands run from the root of `CV-Member3`. Report the commit hash.

## 2. Find the existing dataset (download only if absent)

Member 2 already used the extracted Oxford dataset. Look for it in this order: `$env:PET_RAW_ROOT`, then `data\raw` or a `raw` folder in or next to her existing checkouts. The correct folder contains `images\` and `annotations\trimaps\` directly. Verify:

```powershell
$root = "<the folder you found>"
(Get-ChildItem "$root\images" -Filter *.jpg).Count                                              # must be 7390
(Get-ChildItem "$root\annotations\trimaps" -Filter *.png | ? { $_.Name -notlike '._*' }).Count  # must be 7390
```

If `images` is a junction or link to another checkout, that is fine as long as the counts match. **Only if no complete copy exists:** download `images.tar.gz` and `annotations.tar.gz` from https://www.robots.ox.ac.uk/~vgg/data/pets/, and extract both into one folder outside OneDrive with no extra nested `images\images\` level.

Set the variable permanently (and for the current shell):

```powershell
[Environment]::SetEnvironmentVariable("PET_RAW_ROOT", $root, "User"); $env:PET_RAW_ROOT = $root
```

## 3. Python environment: reuse first

Member 2 trained with CUDA PyTorch (her notes mention Python 3.14 with torch+cu126). Find that interpreter, then check it:

```powershell
$py = "<path to her existing python.exe>"
& $py -c "import sys, torch, torchvision; print(sys.version); print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

- **If it prints a Python ≥ 3.11 and `True` with the GPU name**, reuse it. Install only what is missing: `& $py -m pip install pycocotools matplotlib`. If `pycocotools` fails to install on that Python version, use the fallback below instead.
- **Fallback (no working CUDA PyTorch, or pycocotools will not install):** install Python 3.11 from python.org (with the `py` launcher) if needed, then run `powershell -ExecutionPolicy Bypass -File src\instance\setup_windows.ps1 -DataRoot $root`, open a new terminal, and use `$py = "$HOME\venvs\cv-project\Scripts\python.exe"`.

Record which interpreter and versions you used.

## 4. Verify the code (must pass before any training)

```powershell
& $py -m unittest tests.test_instance_data tests.test_instance_model tests.test_instance_eval tests.test_semantic_pair
```

Expected: `Ran 19 tests ... OK`. Any failure → stop and report.

## 5. Prepare the laptop for long runs

Plug in the charger. Close GPU-heavy apps. Note the current values and prevent sleep while plugged in:

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

Pause OneDrive sync during training if it is running.

## 6. Smoke test and memory probe on this laptop (about 5 minutes)

```powershell
& $py -m src.instance.smoke
& $py -m src.instance.memory_probe
```

In `results\instance\smoke\smoke.json` these must be true: `losses_finite`, `loss_decreased`, `prediction_shapes_ok`, `reload_weights_identical`, `reload_same_detection_counts`. `blank_photo_detections_above_0_5` must be 0. Otherwise stop and report. The probe records this GPU's memory and speed. Settings above 6 GB are expected to be slow; that is fine.

## 7. Training run 1: learning rate 0.0025

```powershell
& $py -m src.instance.train --lr 0.0025
```

It runs 10 epochs on 2,938 TRAIN photos and scores 735 VAL photos after each epoch. It prints progress every 100 iterations and one summary line per epoch. Outputs: `results\instance\runs\lr_0.0025\` (history.csv, curves.png, config.json, summary.json) and checkpoints in `.cache\instance\runs\lr_0.0025\`.

- **Interrupted** (crash, sleep, power loss) → rerun the same command with `--resume`. Never delete the folder to restart.
- **`FloatingPointError: Non-finite loss`** → a legitimate result (this rate diverged). Do not retry with other settings. Record it and continue.
- "already exists" → a safety check. Use `--resume`.

When it finishes, push its results so Ainour can follow along:

```powershell
git add results/instance
git commit -m "Mask R-CNN run lr 0.0025 on Member 2's RTX 4050 (smoke, memory probe, 10 epochs)"
git push origin milestone2/member3-maskrcnn
```

## 8. Training run 2: learning rate 0.005

Only after run 1 has finished (never in parallel):

```powershell
& $py -m src.instance.train --lr 0.005
git add results/instance
git commit -m "Mask R-CNN run lr 0.005 on Member 2's RTX 4050"
git push origin milestone2/member3-maskrcnn
```

The same interruption and divergence rules apply. If this run diverged, still commit and push whatever it wrote.

## 9. Hand over, then STOP

Checkpoints are about 170 MB each. GitHub rejects files over 100 MB, and they are git-ignored on purpose. **Upload both best checkpoints to a OneDrive or Google Drive link for Ainour:**

- `.cache\instance\runs\lr_0.0025\best.pt`
- `.cache\instance\runs\lr_0.005\best.pt` (if that run produced one)

Keep the originals on this laptop: the later TEST step needs them.

Send Ainour a short report:
1. the commit hash and the interpreter and versions used,
2. GPU, driver and free disk space,
3. the test result (step 4),
4. the smoke.json values (step 6),
5. each run's final console line and any interruption or resume,
6. any warnings or errors,
7. the checkpoint link.

**Then stop.** Ainour reviews the VAL results and sends the next commands.

## 10. Only when Ainour sends it: selection on VAL

```powershell
& $py -m src.instance.select
git add results/instance
git commit -m "Select Mask R-CNN setting on VAL"
git push origin milestone2/member3-maskrcnn
```

This applies the rule fixed in advance (highest VAL mask AP@[0.50:0.95]; ties keep the earlier epoch, then the smaller learning rate). It writes `selected.json`, `table_2_3.csv` and `val_curves.png`, and copies the chosen checkpoint to `.cache\instance\selected.pt` with its SHA-256.

## 11. Only when Ainour sends it: the single TEST evaluation

```powershell
& $py -m src.instance.final_test
git add results/instance
git commit -m "Single TEST evaluation of the frozen Mask R-CNN"
git push origin milestone2/member3-maskrcnn
```

It verifies the frozen checkpoint's hash, evaluates TEST once (it refuses a second time), writes `results\instance\test.json` and adds the TEST row to `table_2_3.csv`. It also exports 3,669 prediction files to `.cache\instance\test_export\` for the comparison with the U-Net. **Zip that folder and upload it for Ainour** (it is git-ignored on purpose).

Finally, restore the power settings from step 5. The worktree can stay; do not delete Member 2's own work.
