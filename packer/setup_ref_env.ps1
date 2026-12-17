# Creates the isolated Python environment the engine logit tests use for their PyTorch reference.
# It reuses the installed torch (--system-site-packages) and adds transformers 5.27.1 only inside the venv.
#   ./packer/setup_ref_env.ps1 <build dir>     (engine/build.ps1 prints its build dir)
param([Parameter(Mandatory)][string]$BuildDir)
$ErrorActionPreference = "Stop"
$venv = Join-Path $BuildDir "refenv"
python -m venv --system-site-packages $venv
& "$venv\Scripts\python.exe" -m pip install -q "transformers==5.27.1"
if ($LASTEXITCODE) { throw "pip install failed" }
& "$venv\Scripts\python.exe" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
