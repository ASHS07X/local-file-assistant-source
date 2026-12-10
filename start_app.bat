@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Local File Assistant's Python environment was not found at .venv\Scripts\python.exe.
    echo Please set up the app environment before starting Local File Assistant.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" "%~dp0start_app.py"
if errorlevel 1 pause
