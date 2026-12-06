"""Tests for provider-routed canonical embeddings and explicit lock migration."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit

_LLAMACPP_EMBED_PATH = "C:/models/Embed-Test.gguf"
_LLAMACPP_IDENTITY = "llamacpp:embed-test.gguf"


class _PortStub:
    """Fake ModelPort capturing embed calls with 16-dim vectors."""

    def __init__(self, dim: int = 16):
        self.dim = dim
        self.calls: list[dict] = []

    def embed(self, texts, *, model=None, purpose="semantic_retrieval"):
        self.calls.append({"texts": list(texts), "model": model, "purpose": purpose})
        return [[float(index + 1) for index in range(self.dim)] for _ in texts]


def _drop_fixture_embed_override(bot) -> None:
    bot.__dict__.pop("embed_texts", None)


def _enable_llamacpp(bot, port) -> None:
    bot.config.llm_provider = "llamacpp"
    bot.config.llamacpp_embedding_model_path = _LLAMACPP_EMBED_PATH
    bot._model_port = port


def test_llamacpp_embeddings_route_through_model_port_and_cache(bot):
    _drop_fixture_embed_override(bot)
    port = _PortStub()
    _enable_llamacpp(bot, port)

    vectors = bot.embed_texts(["hello world"])
    assert len(vectors) == 1
    assert len(vectors[0]) == 16
    assert len(port.calls) == 1
    assert port.calls[0]["model"] == _LLAMACPP_IDENTITY

    lock = bot.memory.semantic_memory_status()["embedding_lock"]
    assert lock["model_name"] == _LLAMACPP_IDENTITY
    assert lock["vector_size"] == 16

    # Second request for the same text is a cache hit: no new port call.
    assert bot.embed_texts(["hello world"]) == vectors
    assert len(port.calls) == 1


def test_locked_model_blocks_backend_drift_until_explicit_migration(bot, monkeypatch):
    _drop_fixture_embed_override(bot)

    def fake_ollama_embed(*, model, input):
        return {"embeddings": [[0.5] * 12 for _ in input]}

    monkeypatch.setattr(
        "dadbot.memory.semantic_manager.ollama.embed",
        fake_ollama_embed,
    )

    # Legacy phase: lock to the ollama embedding model at 12 dimensions.
    assert bot.embed_texts(["legacy text"])
    legacy_lock = bot.memory.semantic_memory_status()["embedding_lock"]
    legacy_model = legacy_lock["model_name"]
    assert legacy_model
    assert legacy_lock["vector_size"] == 12

    entry = bot.normalize_memory_entry(
        {
            "summary": "I am saving for an emergency fund.",
            "category": "finance",
        },
    )
    bot.save_memory_catalog([entry])
    assert bot.memory.wait_for_semantic_index_idle(timeout=30)

    # Backend switch without migration: the enforced lock blocks silent drift.
    port = _PortStub()
    _enable_llamacpp(bot, port)
    with pytest.raises(RuntimeError, match="Embedding lock drift"):
        bot.embed_texts(["drift probe"])
    pre_migration_calls = len(port.calls)

    # Explicit migration re-locks and reindexes the committed catalog.
    report = bot.memory.migrate_embedding_version()
    assert report["model_name"] == _LLAMACPP_IDENTITY
    assert report["vector_size"] == 16
    assert report["reindexed"] == 1
    assert report["lock"]["migrated"] is True

    migrated_lock = bot.memory.semantic_memory_status()["embedding_lock"]
    assert migrated_lock["model_name"] == _LLAMACPP_IDENTITY
    assert migrated_lock["vector_size"] == 16
    assert bot.memory.semantic_index_row_count() == 1

    # Post-migration embeddings flow through the port without drift errors.
    assert bot.embed_texts(["fresh text after migration"])
    post_migration_calls = port.calls[pre_migration_calls:]
    assert post_migration_calls
    assert all(call["model"] == _LLAMACPP_IDENTITY for call in post_migration_calls)
