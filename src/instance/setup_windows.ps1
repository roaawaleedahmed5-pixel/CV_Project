# One-time setup of the Mask R-CNN training environment on a Windows NVIDIA laptop.
#
# Usage, from the repository root in PowerShell:
#   powershell -ExecutionPolicy Bypass -File src\instance\setup_windows.ps1 -DataRoot "C:\Users\<you>\Downloads\oxford-iiit-pet"
#
# -DataRoot must contain images\ and annotations\trimaps\ from the official Oxford-IIIT Pet archives.
param(
    [Parameter(Mandatory = $true)][string]$DataRoot,
    [string]$Venv = "$HOME\venvs\cv-project"
)
$ErrorActionPreference = "Stop"

Write-Host "1/5 Checking the dataset folder"
foreach ($sub in "images", "annotations\trimaps") {
    if (-not (Test-Path (Join-Path $DataRoot $sub))) { throw "Missing $sub under $DataRoot" }
}
$jpgs = (Get-ChildItem (Join-Path $DataRoot "images") -Filter *.jpg).Count
$pngs = (Get-ChildItem (Join-Path $DataRoot "annotations\trimaps") -Filter *.png | Where-Object { $_.Name -notlike "._*" }).Count
Write-Host "   photos: $jpgs (expected 7390), trimaps: $pngs (expected 7390)"
if ($jpgs -ne 7390 -or $pngs -ne 7390) { throw "Dataset incomplete" }

Write-Host "2/5 Checking Python 3.11 and the NVIDIA driver"
py -3.11 --version
if ($LASTEXITCODE -ne 0) { throw "Python 3.11 not found. Install it from python.org (tick 'py launcher')." }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ($LASTEXITCODE -ne 0) { throw "nvidia-smi failed: install or update the NVIDIA driver." }

Write-Host "3/5 Creating the virtual environment at $Venv (outside OneDrive on purpose)"
if (-not (Test-Path "$Venv\Scripts\python.exe")) { py -3.11 -m venv $Venv }
$py = "$Venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

Write-Host "4/5 Installing CUDA PyTorch and the project packages (about 3 GB)"
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed" }
& $py -m pip install -r requirements.txt pycocotools
if ($LASTEXITCODE -ne 0) { throw "Package install failed" }
& $py -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('GPU:', torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "PyTorch cannot see the GPU" }

Write-Host "5/5 Setting PET_RAW_ROOT permanently for this user"
[Environment]::SetEnvironmentVariable("PET_RAW_ROOT", $DataRoot, "User")
$env:PET_RAW_ROOT = $DataRoot
Write-Host "Done. Python: $py   PET_RAW_ROOT: $DataRoot"
Write-Host "Open a NEW terminal so PET_RAW_ROOT is visible to new processes."
