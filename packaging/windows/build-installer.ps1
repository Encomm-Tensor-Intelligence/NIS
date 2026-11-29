# NEXUS Inference Studio - build the Windows installer from source.
#
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build-installer.ps1
#
# Steps (each one stops the build if it fails):
#   1. desktop UI: type-check, logic tests, production build
#   2. control service: PyInstaller one-dir package  -> packaging\dist\nis-control
#   3. boot test of that package (starts it in a temporary folder, no model is loaded)
#   4. bundled sidecar refreshed                     -> apps\desktop\src-tauri\binaries
#   5. desktop shell, release build, and the NSIS installer
#      -> apps\desktop\src-tauri\target\release\bundle\nsis\NEXUS Inference Studio_<version>_x64-setup.exe
#
# Needs: Node (npm), the project's .venv with pyinstaller, and the Rust toolchain (rustup).
# The first installer build downloads the NSIS tooling into %LOCALAPPDATA%\tauri.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # packaging/windows -> repo root
Set-Location $root
$py = ".venv\Scripts\python.exe"
$tauri = "apps\desktop\src-tauri"
$sidecar = "$tauri\binaries\nis-control-x86_64-pc-windows-msvc.exe"

# Some machines carry a stray double quote in their PATH (after gradle-8.7\bin on the one this
# was written on). Rust programs - the Tauri bundler among them - read a quote as the start of a
# quoted section, which hides every folder after it, cargo included. Remove quotes for this
# process only; the system's own PATH setting is left untouched.
if ($env:Path -and $env:Path.Contains('"')) {
    Write-Host "[NIS] note: removing a stray double quote from this process's PATH (the system PATH setting has one)" -ForegroundColor DarkYellow
    $env:Path = $env:Path.Replace('"', '')
}

function Step($name) { Write-Host ""; Write-Host "[NIS] $name" -ForegroundColor Cyan }

Step "1/5  Desktop UI"
Push-Location apps\desktop\ui
npm test
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "UI logic tests failed" }
npm run build
Pop-Location
if ($LASTEXITCODE -ne 0) { throw "UI build failed" }

Step "2/5  Control service package"
# Output paths are given explicitly: with a relative spec path PyInstaller would otherwise
# write dist\ and build\ at the current directory instead of under packaging\.
& .venv\Scripts\pyinstaller packaging\windows\nis-control.spec --noconfirm --distpath packaging/dist --workpath packaging/build
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

Step "3/5  Boot test of the packaged service"
& $py packaging\windows\boot_test.py
if ($LASTEXITCODE -ne 0) { throw "The packaged control service failed its boot test" }

Step "4/5  Bundled sidecar"
Copy-Item packaging\dist\nis-control\nis-control.exe $sidecar -Force
Write-Host "      $sidecar"

Step "5/5  Desktop shell and installer"
# Two commands rather than `tauri build`, so the compile step runs under cargo directly.
Push-Location $tauri
cargo build --release
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "Release build of the desktop shell failed" }
npx --yes @tauri-apps/cli@2 bundle --bundles nsis
$bundleExit = $LASTEXITCODE
Pop-Location
if ($bundleExit -ne 0) { throw "Installer bundling failed" }

$installer = Get-ChildItem "$tauri\target\release\bundle\nsis\*.exe" | Sort-Object LastWriteTime | Select-Object -Last 1
Write-Host ""
Write-Host "[NIS] Installer: $($installer.FullName)  ($([math]::Round($installer.Length / 1MB, 1)) MB)" -ForegroundColor Green
