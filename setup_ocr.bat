@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "%~dp0setup_ocr.py"
) else (
    python "%~dp0setup_ocr.py"
)

echo.
pause
