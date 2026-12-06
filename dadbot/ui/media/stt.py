from __future__ import annotations

import streamlit as st

from dadbot.speech import stt as speech_stt


@st.cache_resource(show_spinner=False)
def load_faster_whisper_model(model_name):
    return speech_stt.build_faster_whisper_model(model_name)


@st.cache_resource(show_spinner=False)
def load_openai_whisper_model(model_name):
    return speech_stt.build_openai_whisper_model(model_name)


def transcribe_audio_bytes(
    audio_bytes,
    *,
    backend,
    model_name: str = "base",
    language: str = "en",
):
    # Resolve loaders at call time so tests can monkeypatch this module.
    return speech_stt.transcribe_audio_bytes(
        audio_bytes,
        backend=backend,
        model_name=model_name,
        language=language,
        faster_whisper_loader=load_faster_whisper_model,
        openai_whisper_loader=load_openai_whisper_model,
    )
