"""Tests for the ModelPort image-generation surface."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from dadbot.runtime.model import (
    LlamaCppModelAdapter,
    ModelCallError,
    ModelConfig,
    OllamaModelAdapter,
)

pytestmark = pytest.mark.unit


def _ollama_adapter():
    return OllamaModelAdapter(
        runtime_client=SimpleNamespace(),
        model_runtime=SimpleNamespace(),
        config=ModelConfig(active_model="test-model"),
    )


def test_ollama_find_image_model_returns_first_available(monkeypatch):
    def fake_show(candidate):
        if candidate != "sdxl":
            raise RuntimeError("not pulled")
        return {"model": candidate}

    monkeypatch.setattr("ollama.show", fake_show)
    adapter = _ollama_adapter()
    assert adapter.find_image_model(("flux", "sdxl", "stable-diffusion")) == "sdxl"
    assert adapter.find_image_model(("missing-a", "missing-b")) is None


def test_ollama_generate_image_returns_decoded_bytes(monkeypatch):
    payload = base64.b64encode(b"image-bytes").decode()

    def fake_generate(*, model, prompt, options):
        assert model == "flux"
        assert options == {"num_predict": 1}
        return {"images": [payload]}

    monkeypatch.setattr("ollama.generate", fake_generate)
    adapter = _ollama_adapter()
    assert adapter.generate_image("a portrait", model="flux") == b"image-bytes"


def test_ollama_generate_image_requires_model():
    adapter = _ollama_adapter()
    with pytest.raises(ModelCallError, match="No image model specified"):
        adapter.generate_image("a portrait", model="")


def test_llamacpp_backend_reports_no_image_support(tmp_path):
    chat = tmp_path / "chat.gguf"
    chat.write_bytes(b"gguf")
    adapter = LlamaCppModelAdapter(
        ModelConfig(active_model="local-gguf", provider="llamacpp"),
        model_path=str(chat),
        embedding_model_path="",
    )
    assert adapter.find_image_model(("flux", "sdxl")) is None
    with pytest.raises(ModelCallError, match="not supported"):
        adapter.generate_image("a portrait", model="flux")
