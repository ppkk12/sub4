# Configure, build and test the engine with the VS2022 (Build Tools) toolchain. No Vulkan SDK needed.
#   ./engine/build.ps1 [-Config Release] [-NoVulkan] [-NoTest] [-TestArgs '-R direct_io']
param(
  [string]$Config = "Release",
  [switch]$NoVulkan,
  [switch]$NoTest,
  [string]$TestArgs = "",
  [string]$BuildDir = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
# MSVC object paths are capped at 250 chars and glslang nests deeply: fall back to a short dir
# under %TEMP% when the source tree itself sits on a long path.
$build = if ($BuildDir) { $BuildDir } elseif ($root.Length -gt 80) {
  Join-Path $env:TEMP ("sub4b-" + [BitConverter]::ToString([Security.Cryptography.MD5]::HashData([Text.Encoding]::UTF8.GetBytes($root)), 0, 4).Replace("-", "").ToLower())
} else { Join-Path $root "build" }
Write-Host "build dir: $build"

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "MSVC (VS 2022 Build Tools with C++) not found" }

# Import the x64 developer environment into this PowerShell session.
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
  if ($_ -match "^([^=]+)=(.*)$") { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
}
$cmakeDir = Join-Path $vs "Common7\IDE\CommonExtensions\Microsoft\CMake"
$env:PATH = "$cmakeDir\CMake\bin;$cmakeDir\Ninja;$env:PATH"

$vk = if ($NoVulkan) { "OFF" } else { "ON" }
cmake -S $root -B $build -G Ninja "-DCMAKE_BUILD_TYPE=$Config" "-DSUB4_WITH_VULKAN=$vk"
if ($LASTEXITCODE) { throw "configure failed" }
cmake --build $build
if ($LASTEXITCODE) { throw "build failed" }
if (-not $NoTest) {
  $extra = if ($TestArgs) { $TestArgs.Split(" ") } else { @() }
  ctest --test-dir $build --output-on-failure @extra
  if ($LASTEXITCODE) { throw "tests failed" }
}
