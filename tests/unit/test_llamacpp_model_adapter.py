"""Unit tests for the in-process llama.cpp ModelPort adapter."""

from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import pytest

from dadbot.managers.runtime_client import RuntimeClientManager
from dadbot.runtime.model import LlamaCppModelAdapter, ModelCallError, ModelConfig

pytestmark = pytest.mark.unit


class _FakeLlama:
    instances: ClassVar[list[_FakeLlama]] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.chat_calls: list[dict] = []
        self.embedding_calls: list[list[str]] = []
        type(self).instances.append(self)

    def create_chat_completion(self, *, messages, stream=False, **kwargs):
        self.chat_calls.append({"messages": messages, "stream": stream, **kwargs})
        if stream:
            return iter(
                [
                    {"choices": [{"delta": {"role": "assistant"}}]},
                    {"choices": [{"delta": {"content": "Hel"}}]},
                    {"choices": [{"delta": {"content": "lo."}}]},
                ],
            )
        return {"choices": [{"message": {"content": "Hello there.  \r\n"}}]}

    def create_embedding(self, *, input):
        self.embedding_calls.append(list(input))
        return {"data": [{"embedding": [0.5, 1.0, 1.5]} for _ in input]}

    def tokenize(self, data, add_bos=False, special=True):
        return list(range(len(data.decode("utf-8").split())))


@pytest.fixture
def fake_llama_cpp(monkeypatch):
    _FakeLlama.instances = []
    module = ModuleType("llama_cpp")
    module.Llama = _FakeLlama
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    return module


@pytest.fixture
def gguf_paths(tmp_path):
    chat = tmp_path / "chat.gguf"
    chat.write_bytes(b"gguf")
    embed = tmp_path / "embed.gguf"
    embed.write_bytes(b"gguf")
    return str(chat), str(embed)


def _adapter(gguf_paths, **kwargs):
    chat_path, embed_path = gguf_paths
    config = ModelConfig(active_model="local-gguf", provider="llamacpp")
    return LlamaCppModelAdapter(
        config,
        model_path=chat_path,
        embedding_model_path=embed_path,
        **kwargs,
    )


def test_generate_returns_normalized_text_and_maps_options(fake_llama_cpp, gguf_paths):
    adapter = _adapter(gguf_paths)
    result = adapter.generate(
        [{"role": "user", "content": "hi"}],
        options={"temperature": 0.4, "num_predict": 64, "unknown_key": "dropped"},
    )
    assert result == "Hello there."
    call = _FakeLlama.instances[0].chat_calls[0]
    assert call["stream"] is False
    assert call["temperature"] == 0.4
    assert call["max_tokens"] == 64
    assert "unknown_key" not in call
    assert call["messages"] == [{"role": "user", "content": "hi"}]


def test_generate_stream_invokes_chunk_callback(fake_llama_cpp, gguf_paths):
    adapter = _adapter(gguf_paths)
    chunks: list[str] = []
    result = adapter.generate(
        [{"role": "user", "content": "hi"}],
        stream=True,
        chunk_callback=chunks.append,
    )
    assert chunks == ["Hel", "lo."]
    assert result == "Hello."


def test_generate_async_offloads_sync_core(fake_llama_cpp, gguf_paths):
    adapter = _adapter(gguf_paths)
    result = asyncio.run(adapter.generate_async([{"role": "user", "content": "hi"}]))
    assert result == "Hello there."


def test_embed_returns_one_vector_per_text(fake_llama_cpp, gguf_paths):
    adapter = _adapter(gguf_paths)
    vectors = adapter.embed(["alpha", "beta"])
    assert vectors == [[0.5, 1.0, 1.5], [0.5, 1.0, 1.5]]
    # Embedding model was constructed with embedding=True.
    embedder = _FakeLlama.instances[0]
    assert embedder.kwargs["embedding"] is True


def test_embed_mean_pools_token_level_embeddings(fake_llama_cpp, gguf_paths):
    adapter = _adapter(gguf_paths)

    def nested_embedding(*, input):
        return {"data": [{"embedding": [[1.0, 3.0], [3.0, 5.0]]} for _ in input]}

    adapter._embedding_model()
    _FakeLlama.instances[0].create_embedding = nested_embedding
    assert adapter.embed(["alpha"]) == [[2.0, 4.0]]


def test_missing_model_path_raises_model_call_error(fake_llama_cpp, tmp_path):
    config = ModelConfig(active_model="local-gguf", provider="llamacpp")
    adapter = LlamaCppModelAdapter(
        config,
        model_path=str(tmp_path / "missing.gguf"),
        embedding_model_path="",
    )
    assert adapter.ensure_ready() is False
    with pytest.raises(ModelCallError, match="not found"):
        adapter.generate([{"role": "user", "content": "hi"}])
    with pytest.raises(ModelCallError, match="DADBOT_LLAMACPP_EMBEDDING_MODEL_PATH"):
        adapter.embed(["alpha"])


def test_missing_dependency_raises_model_call_error(monkeypatch, gguf_paths):
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    adapter = _adapter(gguf_paths)
    with pytest.raises(ModelCallError, match="llama-cpp-python is not installed"):
        adapter.generate([{"role": "user", "content": "hi"}])


def test_token_estimation_uses_heuristic_then_tokenizer(fake_llama_cpp, gguf_paths):
    adapter = _adapter(gguf_paths)
    # Before any model load: character heuristic (4 chars/token fallback).
    assert adapter.get_tokenizer() is None
    assert adapter.estimate_token_count("abcdefgh") == 2
    adapter.initialize_tokenizer()
    # Fake tokenizer yields one token per whitespace-separated word.
    assert adapter.estimate_token_count("one two three") == 3


def test_ensure_ready_true_for_existing_file(fake_llama_cpp, gguf_paths):
    adapter = _adapter(gguf_paths)
    assert adapter.ensure_ready() is True


def _readiness_manager(provider, port):
    manager = RuntimeClientManager.__new__(RuntimeClientManager)
    status_messages: list[str] = []
    manager.bot = SimpleNamespace(
        config=SimpleNamespace(llm_provider=provider),
        model_port=port,
        deliver_status_message=lambda message, _callback=None: status_messages.append(message),
        reply_finalization=SimpleNamespace(append_signoff=lambda message: message),
    )
    return manager, status_messages


def test_ensure_ollama_ready_delegates_to_port_for_llamacpp(fake_llama_cpp, gguf_paths):
    adapter = _adapter(gguf_paths)
    manager, status_messages = _readiness_manager("llamacpp", adapter)
    assert manager.ensure_ollama_ready() is True
    assert status_messages == []


def test_ensure_ollama_ready_reports_missing_gguf_for_llamacpp(fake_llama_cpp, tmp_path):
    config = ModelConfig(active_model="local-gguf", provider="llamacpp")
    adapter = LlamaCppModelAdapter(
        config,
        model_path=str(tmp_path / "missing.gguf"),
        embedding_model_path="",
    )
    manager, status_messages = _readiness_manager("llamacpp", adapter)
    assert manager.ensure_ollama_ready() is False
    assert len(status_messages) == 1
