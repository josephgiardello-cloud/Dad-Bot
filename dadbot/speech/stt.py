"""UI-free local speech-to-text service.

Transcribes audio in-process with faster-whisper (preferred) or
openai-whisper. No Streamlit or other UI dependency, so headless callers
(services, tools, tests) can reuse the same pipeline as the UI.
"""

from __future__ import annotations

import threading

from dadbot.utils import create_temp_file_path, safe_unlink

try:
    from faster_whisper import WhisperModel
except ImportError:  # pragma: no cover - optional dependency
    WhisperModel = None

try:
    import whisper as openai_whisper  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    openai_whisper = None

_MODEL_CACHE: dict[tuple[str, str], object] = {}
_CACHE_LOCK = threading.Lock()


def build_faster_whisper_model(model_name):
    """Construct an uncached faster-whisper model."""
    if WhisperModel is None:
        raise RuntimeError("faster-whisper is unavailable")
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def build_openai_whisper_model(model_name):
    """Construct an uncached openai-whisper model."""
    if openai_whisper is None:
        raise RuntimeError("openai-whisper is unavailable")
    return openai_whisper.load_model(model_name)


def _cached_model(backend: str, model_name: str, builder):
    key = (backend, str(model_name))
    with _CACHE_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is None:
            model = builder(model_name)
            _MODEL_CACHE[key] = model
        return model


def load_faster_whisper_model(model_name):
    """Process-wide cached faster-whisper model."""
    return _cached_model("faster_whisper", model_name, build_faster_whisper_model)


def load_openai_whisper_model(model_name):
    """Process-wide cached openai-whisper model."""
    return _cached_model("openai_whisper", model_name, build_openai_whisper_model)


def transcribe_audio_bytes(
    audio_bytes,
    *,
    backend,
    model_name: str = "base",
    language: str = "en",
    faster_whisper_loader=None,
    openai_whisper_loader=None,
):
    """Transcribe WAV audio bytes locally; returns (transcript, error).

    Callers may inject loaders (e.g. UI-level cached loaders); defaults use
    the process-wide model cache.
    """
    if not audio_bytes:
        return "", "No audio data received."

    temp_path = None
    try:
        temp_path = create_temp_file_path(suffix=".wav", prefix="dadbot_stt_")
        with open(temp_path, "wb") as handle:
            handle.write(audio_bytes)

        if backend == "faster_whisper":
            loader = faster_whisper_loader or load_faster_whisper_model
            model = loader(model_name)
            segments, _info = model.transcribe(
                temp_path,
                language=language or None,
                vad_filter=True,
                beam_size=1,
            )
            transcript = " ".join((segment.text or "").strip() for segment in segments).strip()
            return transcript, ""

        if backend == "openai_whisper":
            loader = openai_whisper_loader or load_openai_whisper_model
            model = loader(model_name)
            result = model.transcribe(temp_path, language=language or None, fp16=False)
            transcript = str((result or {}).get("text") or "").strip()
            return transcript, ""

        return "", f"Unsupported STT backend: {backend}"
    except Exception as exc:  # noqa: BLE001 - transcription errors are reported to the caller
        return "", f"Transcription failed: {exc}"
    finally:
        if temp_path:
            safe_unlink(temp_path)
