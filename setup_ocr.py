"""Check local Tesseract OCR and its English/Tamil language data."""

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path


def find_tesseract():
    detected = shutil.which("tesseract")
    if detected:
        return detected
    if os.name == "nt":
        for root in (os.environ.get("ProgramFiles", "C:/Program Files"),
                     os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")):
            candidate = Path(root) / "Tesseract-OCR" / "tesseract.exe"
            if candidate.is_file():
                return str(candidate)
    return None


def main():
    executable = find_tesseract()
    if not importlib.util.find_spec("pytesseract"):
        print("Python OCR bridge is missing. From this folder, install project packages with:")
        print("  .venv\\Scripts\\python.exe -m pip install -r requirements.txt")
        return 1
    if not executable:
        print("Tesseract OCR is not installed or not on PATH.")
        print("Install Tesseract OCR for Windows, and select the English (eng) and Tamil (tam) language data.")
        print("Windows installer: https://github.com/UB-Mannheim/tesseract/wiki")
        print("Then reopen this terminal or restart Local File Assistant and run setup_ocr.bat again.")
        return 1

    print(f"Tesseract found: {executable}")
    try:
        result = subprocess.run(
            [executable, "--list-langs"], capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Tesseract could not be checked: {error}")
        return 1
    languages = set(result.stdout.splitlines()) | set(result.stderr.splitlines())
    missing = [language for language in ("eng", "tam") if language not in languages]
    if missing:
        print("Missing language data: " + ", ".join(missing))
        print("Rerun the Tesseract installer and add the English and Tamil traineddata files.")
        print("Installer and language setup: https://github.com/UB-Mannheim/tesseract/wiki")
        return 1
    print("OCR is ready for English and Tamil. Image and scanned-PDF OCR runs locally.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
