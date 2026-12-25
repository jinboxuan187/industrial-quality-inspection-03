@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "YOLO_OFFLINE=true"
set "YOLO_CONFIG_DIR=%CD%\runtime"
if defined QC_PYTHON goto launch
if exist "%CD%\.venv\Scripts\python.exe" set "QC_PYTHON=%CD%\.venv\Scripts\python.exe"
if defined QC_PYTHON goto launch
if exist "%USERPROFILE%\.conda\environments.txt" for /f "usebackq delims=" %%E in ("%USERPROFILE%\.conda\environments.txt") do if /i "%%~nxE"=="yolo" if exist "%%E\python.exe" set "QC_PYTHON=%%E\python.exe"
if not defined QC_PYTHON set "QC_PYTHON=python"
:launch
"%QC_PYTHON%" -m scripts.launch03 %*
if errorlevel 1 (
 if /i "%~1"=="--check" exit /b 1
 echo Please see README.md and check the Python environment and assets.
 pause
)
