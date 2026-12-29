@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py data\images\16.png --paper landscape
) else (
    py -3.12 app.py data\images\16.png --paper landscape
)
if errorlevel 1 (
    echo Please check the installation steps in README.md.
    pause
)
