# Builds dist\Astrokit\Astrokit.exe and checks it with the built-in selftest.
# Run it from an activated virtual environment that has the project and PyInstaller:  pip install -e . pyinstaller
param(
    [string]$Python = "python"  # the python of the active virtual environment
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

& $Python -m PyInstaller packaging\astrokit.spec --noconfirm --distpath dist --workpath build\pyinstaller
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$exe = Join-Path $root "dist\Astrokit\Astrokit.exe"
$report = Join-Path $env:TEMP "astrokit_selftest_report.txt"
Remove-Item $report -ErrorAction SilentlyContinue
$process = Start-Process $exe -ArgumentList "--selftest", "`"$report`"" -PassThru -Wait
Get-Content $report
if ($process.ExitCode -ne 0) { throw "the selftest of the packaged program failed" }
$size = (Get-ChildItem (Join-Path $root "dist\Astrokit") -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
"Astrokit.exe is ready: {0} ({1:N0} MB in the folder)" -f $exe, $size
