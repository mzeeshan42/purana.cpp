# Builds purana.exe from src/purana.cpp with MinGW-w64 g++ (MSYS2 UCRT64 by default).
# usage: .\build.ps1 [-Gxx path\to\g++.exe]
param([string]$Gxx = "")

if (-not $Gxx) {
    $cmd = Get-Command g++ -ErrorAction SilentlyContinue
    if ($cmd) { $Gxx = $cmd.Source }
    elseif (Test-Path "C:\msys64\ucrt64\bin\g++.exe") { $Gxx = "C:\msys64\ucrt64\bin\g++.exe" }
    else { Write-Error "g++ not found: install MSYS2 (pacman -S mingw-w64-ucrt-x86_64-gcc) or pass -Gxx"; exit 1 }
}
$env:PATH = (Split-Path $Gxx) + ";" + $env:PATH
Push-Location $PSScriptRoot
try {
    & $Gxx -O2 -std=c++17 -static src/purana.cpp -o purana.exe
    if ($LASTEXITCODE -ne 0) { Write-Error "build failed"; exit $LASTEXITCODE }
    Write-Host ("built purana.exe ({0:N0} KB) with {1}" -f ((Get-Item purana.exe).Length / 1KB), $Gxx)
} finally { Pop-Location }
