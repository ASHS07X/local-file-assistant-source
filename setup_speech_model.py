"""Download and validate the local multilingual speech model once."""

import os

from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download

from main import SPEECH_MODEL_DIR, SPEECH_MODEL_REPO_ID


def main():
    SPEECH_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading the multilingual Whisper small model to local Local File Assistant data…")
    model_path = snapshot_download(
        repo_id=SPEECH_MODEL_REPO_ID,
        local_dir=str(SPEECH_MODEL_DIR),
    )
    print("Checking the downloaded model with CPU int8…")
    model = WhisperModel(
        str(model_path),
        device="cpu",
        compute_type="int8",
        cpu_threads=max(2, min(os.cpu_count() or 4, 8)),
    )
    del model
    print("Offline speech model is ready. Microphone audio will be transcribed locally.")


if __name__ == "__main__":
    main()
