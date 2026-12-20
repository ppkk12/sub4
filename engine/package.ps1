# Builds sub4-win-x64.zip (sub4.exe, LICENSE, README.md) and prints its SHA-256.
#   pwsh engine/package.ps1 [-NoBuild] [-OutDir out]
param([switch]$NoBuild, [string]$BuildDir = "", [string]$OutDir = "")
$ErrorActionPreference = "Stop"
$engine = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Split-Path -Parent $engine
if (-not $OutDir) { $OutDir = Join-Path $repo "out" }
if (-not $BuildDir) {
  # the same choice as build.ps1
  $BuildDir = if ($engine.Length -gt 80) {
    Join-Path $env:TEMP ("sub4b-" + [BitConverter]::ToString([Security.Cryptography.MD5]::HashData([Text.Encoding]::UTF8.GetBytes($engine)), 0, 4).Replace("-", "").ToLower())
  } else { Join-Path $engine "build" }
}
if (-not $NoBuild) { & (Join-Path $engine "build.ps1") -NoTest -BuildDir $BuildDir }
$exe = Join-Path $BuildDir "sub4.exe"
$version = & $exe --version
if ($LASTEXITCODE) { throw "sub4.exe does not run" }

# The exe has to start on a PC without Visual Studio: Windows' own DLLs only.
$bytes = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($exe))
$bad = [regex]::Matches($bytes, "(?i)\b(vcruntime|msvcp|ucrtbase|api-ms-win-crt|vcomp)[\w-]*\.dll") | ForEach-Object Value | Sort-Object -Unique
if ($bad) { throw "sub4.exe needs the VC++ runtime: $bad" }

New-Item -ItemType Directory -Force $OutDir | Out-Null
$zip = Join-Path $OutDir "sub4-win-x64.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $exe, (Join-Path $repo "LICENSE"), (Join-Path $repo "README.md") -DestinationPath $zip
$hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
Write-Host "$version"
Write-Host ("{0}  {1:N1} MiB" -f $zip, ((Get-Item $zip).Length / 1MB))
Write-Host "SHA-256 $hash"
