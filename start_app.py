"""Run the local assistant server and open its browser window."""

from pathlib import Path
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser


APP_DIR = Path(__file__).resolve().parent
APP_URL = "http://127.0.0.1:8000"
LOCAL_PROBE_URL = "http://127.0.0.1:8000/"
STARTUP_TIMEOUT_SECONDS = 45


def is_local_assistant_ready():
    try:
        with urllib.request.urlopen(LOCAL_PROBE_URL, timeout=1.5) as response:
            if response.status != 200:
                return False
            page = response.read(4096).decode("utf-8", errors="replace").lower()
            return "<title>local_assistant ai" in page
    except (OSError, urllib.error.URLError):
        return False


def installed_chromium_browsers():
    roots = [
        os.environ.get("PROGRAMFILES", ""),
        os.environ.get("PROGRAMFILES(X86)", ""),
        os.environ.get("LOCALAPPDATA", ""),
    ]
    relative_paths = (
        Path("Google") / "Chrome" / "Application" / "chrome.exe",
        Path("Microsoft") / "Edge" / "Application" / "msedge.exe",
    )
    seen = set()
    for root in roots:
        if not root:
            continue
        for relative_path in relative_paths:
            browser_path = Path(root) / relative_path
            key = str(browser_path).casefold()
            if key not in seen and browser_path.is_file():
                seen.add(key)
                yield browser_path


def open_app_window():
    for browser_path in installed_chromium_browsers():
        try:
            subprocess.Popen(
                [str(browser_path), f"--app={APP_URL}"],
                cwd=str(APP_DIR),
                close_fds=True,
            )
            return True
        except OSError:
            continue
    try:
        return bool(webbrowser.open(APP_URL, new=2, autoraise=True))
    except (webbrowser.Error, OSError):
        return False


def wait_for_app(server_process):
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if server_process.poll() is not None:
            return False
        if is_local_assistant_ready():
            return True
        time.sleep(0.25)
    return False


def stop_server(server_process):
    if server_process is None or server_process.poll() is not None:
        return
    server_process.terminate()
    try:
        server_process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        server_process.kill()
        server_process.wait()


def main():
    server_process = None
    try:
        if not is_local_assistant_ready():
            command = [
                sys.executable,
                "-m",
                "uvicorn",
                "main:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--log-level",
                "warning",
                "--no-access-log",
            ]
            print("Starting Local File Assistant…", flush=True)
            server_process = subprocess.Popen(command, cwd=str(APP_DIR))
            if not wait_for_app(server_process):
                raise RuntimeError(
                    "Local File Assistant did not start. Check the server messages above and make sure port 8000 is free."
                )
        else:
            print("Local File Assistant is already running; opening it in your browser.", flush=True)

        print(f"Opening {APP_URL}", flush=True)
        if not open_app_window():
            print("The browser could not be opened automatically. Copy this local address:", flush=True)
            print(APP_URL, flush=True)

        if server_process is not None:
            print("Keep this window open while using Local File Assistant. Press Ctrl+C to stop it.", flush=True)
            return server_process.wait()
        return 0
    except KeyboardInterrupt:
        print("\nStopping Local File Assistant…", flush=True)
        return 0
    except RuntimeError as error:
        print(str(error), file=sys.stderr, flush=True)
        return 1
    finally:
        stop_server(server_process)


if __name__ == "__main__":
    raise SystemExit(main())
