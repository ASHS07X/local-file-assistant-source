"""Install offline Kokoro English and Kuyil Tamil voices once while online."""

import hashlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path


REPOSITORY_ARCHIVE = "https://github.com/zhagaramlabs/kuyil/archive/refs/heads/main.zip"
KUYIL_MODEL_REPOSITORIES = {
    "1.4m": "zhagaramlabs/kuyil-1.4m",
    "5m": "zhagaramlabs/kuyil-5m",
    "20m": "zhagaramlabs/kuyil-20m",
}
KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
KOKORO_ASSETS = {
    "kokoro-v1.0.onnx": (
        f"{KOKORO_RELEASE}/kokoro-v1.0.onnx",
        "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a",
    ),
    "voices-v1.0.bin": (
        f"{KOKORO_RELEASE}/voices-v1.0.bin",
        "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    ),
}
RUNTIME_FILES = ("synth.py", "frontend.py", "model.py", "prepare.py", "resynth.py", "LICENSE")


def local_data_dir():
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data and "#!sandbox." not in local_app_data.lower():
        root = Path(local_app_data)
    else:
        profile = os.environ.get("USERPROFILE")
        root = Path(profile) / "AppData" / "Local" if profile else Path.home() / "AppData" / "Local"
    return root / "Local File Assistant" / "speech-models"


def install_python_runtime():
    python = sys.executable
    print("Installing the CPU-only PyTorch runtime for Kuyil…")
    subprocess.run(
        [
            python,
            "-m",
            "pip",
            "install",
            "torch",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        ],
        check=True,
    )
    print("Installing Kuyil's local inference dependencies…")
    subprocess.run(
        [
            python,
            "-m",
            "pip",
            "install",
            "numpy>=2.0.2",
            "scipy",
            "soundfile",
            "onnxruntime",
            "pyarrow",
            "cmudict",
            "uraikal>=0.1,<0.2",
            "safetensors>=0.8.0",
            "huggingface_hub",
            "kokoro-onnx==0.6.1",
        ],
        check=True,
    )


def install_runtime(destination):
    if (destination / "synth.py").is_file() and (destination / "LICENSE").is_file():
        print(f"Kuyil runtime already exists: {destination}")
        return

    print("Downloading Kuyil's inference code and license…")
    with urllib.request.urlopen(REPOSITORY_ARCHIVE, timeout=60) as response:
        archive_data = response.read()

    with tempfile.TemporaryDirectory(prefix="local_assistant-kuyil-") as temporary:
        temporary_dir = Path(temporary)
        with zipfile.ZipFile(io.BytesIO(archive_data)) as archive:
            wanted = {f"/{name}" for name in RUNTIME_FILES}
            for info in archive.infolist():
                relative = "/" + "/".join(Path(info.filename).parts[1:])
                if relative not in wanted:
                    continue
                extracted = archive.read(info)
                (temporary_dir / Path(relative).name).write_bytes(extracted)

        missing = [name for name in RUNTIME_FILES if not (temporary_dir / name).is_file()]
        if missing:
            raise RuntimeError("Kuyil source archive is missing: " + ", ".join(missing))

        destination.parent.mkdir(parents=True, exist_ok=True)
        staged = destination.with_name(destination.name + ".setup")
        if staged.exists():
            shutil.rmtree(staged)
        staged.mkdir()
        for name in RUNTIME_FILES:
            shutil.copy2(temporary_dir / name, staged / name)
        if destination.exists():
            shutil.rmtree(destination)
        staged.replace(destination)


def install_model(repository, destination):
    required = (
        destination / "config.json",
        destination / "model.safetensors",
        destination / "pivo" / "onnx" / "conditioning.onnx",
        destination / "pivo" / "onnx" / "vocoder_step.onnx",
    )
    if all(path.is_file() for path in required):
        print(f"Kuyil model already exists: {destination}")
        return

    from huggingface_hub import snapshot_download

    staged = destination.with_name(destination.name + ".setup")
    if staged.exists():
        shutil.rmtree(staged)
    print("Downloading Kuyil's Tamil model and local vocoder…")
    snapshot_download(repo_id=repository, local_dir=str(staged))
    if not all(
        (staged / path.relative_to(destination)).is_file() for path in required
    ):
        raise RuntimeError("The downloaded Kuyil model is incomplete.")
    if destination.exists():
        shutil.rmtree(destination)
    staged.replace(destination)


def download_verified(url, destination, expected_sha256):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if sha256_file(destination) == expected_sha256:
            print(f"Verified model asset already exists: {destination.name}")
            return

    temporary = destination.with_name(destination.name + ".download")
    if temporary.exists():
        temporary.unlink()
    print(f"Downloading {destination.name}…")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=90) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected_sha256:
            raise RuntimeError(f"Checksum verification failed for {destination.name}.")
        temporary.replace(destination)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def install_kokoro_assets(destination):
    destination.mkdir(parents=True, exist_ok=True)
    for filename, (url, checksum) in KOKORO_ASSETS.items():
        download_verified(url, destination / filename, checksum)


def main():
    if Path(sys.executable).parent.name.casefold() != "scripts":
        print("Run this setup from Local File Assistant's .venv\\Scripts\\python.exe.")
        raise SystemExit(2)

    root = local_data_dir()
    runtime = root / "kuyil-runtime"
    kokoro_dir = root / "kokoro"
    install_python_runtime()
    install_kokoro_assets(kokoro_dir)
    install_runtime(runtime)
    models = {}
    for size, repository in KUYIL_MODEL_REPOSITORIES.items():
        model_dir = root / f"kuyil-{size}"
        install_model(repository, model_dir)
        models[size] = model_dir

    print("Checking the offline Kokoro English voice…")
    from kokoro_onnx import Kokoro

    english = Kokoro(
        str(kokoro_dir / "kokoro-v1.0.onnx"),
        str(kokoro_dir / "voices-v1.0.bin"),
    )
    english_sample, _ = english.create(
        "Good evening. All systems are ready.",
        voice="bm_fable",
        speed=1.0,
        lang="en-gb",
    )
    if len(english_sample) == 0:
        raise RuntimeError("Kokoro returned empty English audio.")

    print("Checking the offline Kuyil Tamil voices…")
    sys.path.insert(0, str(runtime))
    import synth

    for size, model_dir in models.items():
        speak, voices = synth.load(str(model_dir))
        sample = speak("வணக்கம், நான் குயில்.", "male" if "male" in voices else voices[0])
        if len(sample) == 0:
            raise RuntimeError(f"The Kuyil {size} voice returned empty audio.")
        del speak, sample
        print(f"Kuyil {size} is ready.")

    print("Kokoro English and Kuyil Tamil are ready for offline speech playback.")


if __name__ == "__main__":
    main()
