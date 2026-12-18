@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0.." || exit /b 1
set "RT=%CD%\desktop\.runtime"
set "PY=%RT%\.venv\Scripts\python.exe"
set "UV=%RT%\uv.exe"
set "UV_PYTHON_INSTALL_DIR=%RT%\python"
set "UV_PYTHON_BIN_DIR=%RT%\bin"
set "UV_PYTHON_INSTALL_REGISTRY=0"
set "UV_CACHE_DIR=%RT%\cache"
set "UV_NO_CONFIG=1"
set "UV_LINK_MODE=copy"
set "UV_NO_CACHE=1"
set "VIRTUAL_ENV="
set "PYTHONHOME="
set "PYTHONPATH="
if exist "%PY%" goto ready
echo Preparing the local Titan desktop. The first launch needs internet access.
if not exist "%RT%" mkdir "%RT%" || goto failed
rem Extract just uv.exe from the pinned PyPI wheel without installing system software.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue';" ^
  "$exeHash='6f6a56ca3972fb9cee588969bb47ae8578c8a19e484eb3cb6bea3aeaca8f4646';" ^
  "function Get-TitanDigest($path) { [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes($path))).Replace('-','') };" ^
  "if ((Test-Path -LiteralPath $env:UV) -and (Get-TitanDigest $env:UV) -eq $exeHash) { exit 0 };" ^
  "$url='https://files.pythonhosted.org/packages/bf/58/06a44d31faa6c149eb8ff52b5f8788a1a7ab49a99600d648c49c96d0f53d/uv-0.14.0-py3-none-win_amd64.whl';" ^
  "$wheel=Join-Path $env:RT ('uv-'+[guid]::NewGuid()+'.whl');" ^
  "try { Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $wheel -TimeoutSec 180;" ^
  "if ((Get-TitanDigest $wheel) -ne 'bf2aa77b0798ddc74520593c4a89f37deca603761eec08a792587a934f42ecb3') { throw 'Package checksum mismatch' };" ^
  "Add-Type -AssemblyName System.IO.Compression.FileSystem; $zip=[IO.Compression.ZipFile]::OpenRead($wheel);" ^
  "try { [IO.Compression.ZipFileExtensions]::ExtractToFile($zip.GetEntry('uv-0.14.0.data/scripts/uv.exe'),$env:UV,$true) } finally { $zip.Dispose() };" ^
  "if ((Get-TitanDigest $env:UV) -ne $exeHash) { throw 'uv executable checksum mismatch' }" ^
  "} finally { Remove-Item -LiteralPath $wheel -Force -ErrorAction SilentlyContinue }"
if errorlevel 1 goto failed
echo Preparing local Python 3.12.16...
"%UV%" venv --managed-python --python 3.12.16 "%RT%\.venv" 2>"%RT%\python-install.log"
if not errorlevel 1 goto ready
rem On restricted volumes the Python download can succeed but the optional 3.12 alias can fail.
set "BASE=%UV_PYTHON_INSTALL_DIR%\cpython-3.12.16-windows-x86_64-none\python.exe"
if not exist "%BASE%" (
    type "%RT%\python-install.log"
    goto failed
)
"%UV%" venv --no-python-downloads --python "%BASE%" "%RT%\.venv"
if errorlevel 1 goto failed

:ready
"%PY%" -I -u setup_gui.py %*
if errorlevel 1 goto failed
popd
if "%~1"=="" pause
exit /b 0

:failed
echo Titan setup or startup failed. Check the message above and retry in a writable, extracted folder.
popd
if "%~1"=="" pause
exit /b 1
