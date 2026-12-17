# Upload model.sub4, tokenizer.json, the model card and LICENSE to a Hugging Face model repository.
#   ./hub/upload.ps1 -Repo NAME/REPO -GitHub https://github.com/NAME/REPO [-ModelDir models] [-Private] [-DryRun]
# Needs `pip install -U huggingface_hub` and `hf auth login` (a token with write access).
# The files are hard-linked into hub/stage (no 24 GiB copy), so ModelDir must be on the same drive as this folder.
# An interrupted upload resumes when the same command is run again.
param(
  [Parameter(Mandatory)][string]$Repo,
  [Parameter(Mandatory)][string]$GitHub,
  [string]$ModelDir = "models",
  [switch]$Private,
  [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$hub = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $hub
if (-not [IO.Path]::IsPathRooted($ModelDir)) { $ModelDir = Join-Path $root $ModelDir }
if ($Repo -notmatch '^[\w.-]+/[\w.-]+$') { throw "-Repo must look like NAME/REPO" }
$GitHub = $GitHub.TrimEnd("/")

$model = Join-Path $ModelDir "model.sub4"
$tok = Join-Path $ModelDir "tokenizer.json"
foreach ($f in $model, $tok) { if (-not (Test-Path $f)) { throw "missing $f" } }

# The header must say format v3 and the file must be complete.
$check = @'
import os, sys
sys.path.insert(0, sys.argv[1])
import sub4_format as F
r = F.Sub4Reader(sys.argv[2])
size = os.path.getsize(sys.argv[2])
print(f"{sys.argv[2]}: version {r.header.version}, {r.header.chunk_count} chunks, {size / 2**30:.2f} GiB")
sys.exit(0 if r.header.version == 3 and r.header.file_bytes == size else 1)
'@
python -c $check (Join-Path $root "packer") $model
if ($LASTEXITCODE) { throw "model.sub4 is not a complete v3 pack" }

$stage = Join-Path $hub "stage"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory $stage | Out-Null
foreach ($f in $model, $tok) { New-Item -ItemType HardLink -Path (Join-Path $stage (Split-Path -Leaf $f)) -Target $f | Out-Null }
Copy-Item (Join-Path $root "LICENSE") $stage
$card = (Get-Content -Raw -Encoding utf8 (Join-Path $hub "MODEL_CARD.md")).Replace("{{HF_REPO}}", $Repo).Replace("{{GITHUB_URL}}", $GitHub)
[IO.File]::WriteAllText((Join-Path $stage "README.md"), $card, [Text.UTF8Encoding]::new($false))
Get-ChildItem $stage | Format-Table Name, Length

if ($DryRun) { Write-Host "dry run: would upload $stage to $Repo"; exit 0 }
hf auth whoami
if ($LASTEXITCODE) { throw "not logged in: run hf auth login" }
$vis = if ($Private) { "--private" } else { "--no-private" }
hf upload $Repo $stage . --repo-type model $vis --commit-message "Upload Sub4 pack of Qwen4-35B-A3B"
if ($LASTEXITCODE) { throw "upload failed (run the same command again to resume)" }
Write-Host "done: https://huggingface.co/$Repo"
