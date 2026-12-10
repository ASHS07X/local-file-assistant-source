@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Local File Assistant's Python environment was not found at .venv\Scripts\python.exe.
    echo Please set up the app environment before installing the speech model.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" setup_speech_model.py
if errorlevel 1 (
    echo Speech model setup failed. Check your internet connection and try again.
    pause
    exit /b 1
)

pause
