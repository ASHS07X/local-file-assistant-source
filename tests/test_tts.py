import sys

import pytest
from fastapi import HTTPException

import main


@pytest.fixture
def isolated_tts_data(monkeypatch, tmp_path):
    data_dir = tmp_path / "Local File Assistant"
    data_dir.mkdir()
    monkeypatch.setattr(main, "LOCAL_DATA_DIR", data_dir)
    monkeypatch.setattr(main, "DB_PATH", data_dir / "local_assistant_chat.db")
    monkeypatch.setattr(main, "ATTACHMENTS_DIR", data_dir / "attachments")
    main.init_db()


class FakeSoundFile:
    @staticmethod
    def write(target, audio, sample_rate, format=None, subtype=None):
        target.write(b"RIFF-fake-wav")


def install_fake_soundfile(monkeypatch):
    monkeypatch.setitem(sys.modules, "soundfile", FakeSoundFile)


def test_voice_settings_default_and_persist(isolated_tts_data):
    settings = main.get_settings()
    assert settings["english_voice"] == "bm_fable"
    assert settings["tamil_model_size"] == "1.4m"

    updated = main.update_settings(
        {
            "english_voice": "bm_george",
            "tamil_voice": "female",
            "tamil_model_size": "20m",
            "speech_rate": 0.9,
        }
    )

    assert updated["english_voice"] == "bm_george"
    assert updated["tamil_voice"] == "female"
    assert updated["tamil_model_size"] == "20m"
    assert updated["speech_rate"] == 0.9
    main.init_db()
    persisted = main.get_settings()
    assert persisted["english_voice"] == "bm_george"
    assert persisted["tamil_model_size"] == "20m"
    assert persisted["speech_rate"] == 0.9


def test_voice_settings_reject_unsupported_models(isolated_tts_data):
    with pytest.raises(HTTPException) as english_error:
        main.update_settings({"english_voice": "not-a-kokoro-voice"})
    assert english_error.value.status_code == 400
    with pytest.raises(HTTPException) as tamil_error:
        main.update_settings({"tamil_model_size": "100m"})
    assert tamil_error.value.status_code == 400


def test_english_tts_uses_selected_local_voice_and_speed(isolated_tts_data, monkeypatch):
    install_fake_soundfile(monkeypatch)
    calls = []

    class FakeSynthesizer:
        def create(self, text, **options):
            calls.append((text, options))
            return [0.0, 0.1, -0.1], 24000

    monkeypatch.setattr(main, "load_kokoro_synthesizer", lambda: FakeSynthesizer())
    response = main.speak_english(
        {
            "text": "Hello **world**. [Read more](https://example.com)",
            "voice": "bm_george",
            "speed": 0.9,
        }
    )

    assert response.media_type == "audio/wav"
    assert response.body.startswith(b"RIFF")
    assert calls == [
        (
            "Hello world. Read more",
            {"voice": "bm_george", "speed": 0.9, "lang": "en-gb"},
        )
    ]


def test_tamil_tts_passes_selected_kuyil_size(isolated_tts_data, monkeypatch):
    install_fake_soundfile(monkeypatch)
    calls = []

    def fake_loader(model_size):
        calls.append(model_size)
        return (lambda text, voice: [0.0, 0.1]), ["female", "male"]

    monkeypatch.setattr(main, "load_kuyil_synthesizer", fake_loader)
    response = main.speak_tamil({"text": "வணக்கம்", "voice": "male", "model_size": "5m"})

    assert response.media_type == "audio/wav"
    assert calls == ["5m"]


def test_missing_english_model_returns_setup_guidance(isolated_tts_data, monkeypatch, tmp_path):
    install_fake_soundfile(monkeypatch)
    monkeypatch.setattr(main, "KOKORO_MODEL_PATH", tmp_path / "missing-kokoro.onnx")
    monkeypatch.setattr(main, "KOKORO_VOICES_PATH", tmp_path / "missing-voices.bin")

    with pytest.raises(HTTPException) as error:
        main.speak_english({"text": "Hello, Local File Assistant."})
    assert error.value.status_code == 503
    assert "setup_tts_model.bat" in error.value.detail


def test_missing_tamil_model_returns_setup_guidance(isolated_tts_data, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "KUYIL_RUNTIME_DIR", tmp_path / "missing-runtime")
    monkeypatch.setitem(main.KUYIL_MODEL_DIRS, "1.4m", tmp_path / "missing-kuyil")

    with pytest.raises(HTTPException) as error:
        main.speak_tamil({"text": "வணக்கம்", "voice": "male", "model_size": "1.4m"})
    assert error.value.status_code == 503
    assert "setup_tts_model.bat" in error.value.detail
