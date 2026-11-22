# NEXUS Inference Studio - Windows dev launcher
# Starts the FastAPI control plane (serves UI at http://127.0.0.1:7331)
# and opens the default browser.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)  # packaging/windows -> repo root
Set-Location $root

if (-not (Test-Path ".venv/Scripts/python.exe")) {
    Write-Host "[NIS] creating venv + installing pinned deps..."
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --quiet -r requirements.txt pytest pytest-asyncio
}

if (-not (Test-Path "backend_store/llama.cpp/b12631/bin/llama-server.exe")) {
    Write-Host "[NIS] downloading pinned llama.cpp b12631 CUDA 13.5 backend..."
    New-Item -ItemType Directory -Force -Path backend_store/llama.cpp/b12631 | Out-Null
    Push-Location backend_store/llama.cpp/b12631
    Invoke-WebRequest -Uri "https://github.com/ggml-org/llama.cpp/releases/download/b12631/llama-b12631-bin-win-cuda-13.5-x64.zip" -OutFile "llama-bin.zip"
    Invoke-WebRequest -Uri "https://github.com/ggml-org/llama.cpp/releases/download/b12631/cudart-llama-bin-win-cuda-13.5-x64.zip" -OutFile "cudart.zip"
    Expand-Archive -Path "llama-bin.zip" -DestinationPath "bin" -Force
    Expand-Archive -Path "cudart.zip" -DestinationPath "bin" -Force
    Pop-Location
}

Write-Host "[NIS] starting control plane on http://127.0.0.1:7331 ..."
Start-Process -FilePath ".venv\Scripts\python.exe" -ArgumentList "-m","services.control.main" -WorkingDirectory $root -WindowStyle Hidden
Start-Sleep -Seconds 6
Start-Process "http://127.0.0.1:7331/"
Write-Host "[NIS] UI: http://127.0.0.1:7331  |  API: http://127.0.0.1:7331/v1"
