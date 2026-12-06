"""In-process llama.cpp-backed implementation of ModelPort.

Loads GGUF chat/embedding models through ``llama-cpp-python`` so generation and
embeddings run inside the Dad-Bot process with no model daemon and no network
egress. ``llama_cpp`` is imported lazily so the adapter module can always be
imported; the optional dependency is only required when the backend is used.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dadbot.core.execution_boundary import ModelGatewayScope
from dadbot.core.execution_context import (
    ensure_execution_trace_root,
    record_execution_step,
    record_external_system_call,
)
from dadbot.runtime.model.model_call_port import (
    DeterminismContext,
    ModelCallError,
    ModelConfig,
    ModelPort,
)

_PROVIDER = "llamacpp"

# Ollama-style option names accepted from callers, mapped to llama.cpp
# chat-completion keyword arguments.
_OPTION_KEY_MAP = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "seed": "seed",
    "stop": "stop",
    "num_predict": "max_tokens",
    "max_tokens": "max_tokens",
    "repeat_penalty": "repeat_penalty",
}

_DEFAULT_CONTEXT_TOKENS = 8192
_FALLBACK_CHARS_PER_TOKEN = 4

_dynamic_backend_state = {"loaded": False}


def _ensure_dynamic_backends(llama_cpp: Any) -> None:
    """Register dynamically-built ggml backends (GGML_BACKEND_DL builds).

    Official llama.cpp binaries ship CPU backends as loadable modules
    (e.g. ggml-cpu-alderlake.dll) that must be registered explicitly before
    any model loads. Static builds (the default wheel) have no loader symbol
    or no backend modules, making this a safe no-op.
    """
    if _dynamic_backend_state["loaded"]:
        return
    _dynamic_backend_state["loaded"] = True
    try:
        import ctypes

        lib_dir = Path(llama_cpp.__file__).resolve().parent / "lib"
        ggml_handle = None
        for name in ("ggml.dll", "libggml.so", "libggml.dylib"):
            candidate = lib_dir / name
            if candidate.is_file():
                ggml_handle = ctypes.CDLL(str(candidate))
                break
        if ggml_handle is None:
            return
        loader = getattr(ggml_handle, "ggml_backend_load_all_from_path", None)
        if loader is not None:
            loader.argtypes = [ctypes.c_char_p]
            loader.restype = None
            loader(str(lib_dir).encode("utf-8"))
            return
        fallback = getattr(ggml_handle, "ggml_backend_load_all", None)
        if fallback is not None:
            fallback.restype = None
            fallback()
    except Exception:  # noqa: BLE001 - static builds register backends themselves
        return


def _load_llama_cpp() -> Any:
    """Import llama_cpp lazily with a clear optional-dependency error."""
    try:
        import llama_cpp
    except Exception as exc:  # surface any import failure uniformly
        raise ModelCallError(
            "llama-cpp-python is not installed; install the optional extra "
            "(pip install 'dad-bot[llamacpp]') to use the llamacpp backend",
        ) from exc
    if llama_cpp is None:  # defensive: sys.modules poisoning in tests
        raise ModelCallError(
            "llama-cpp-python is not installed; install the optional extra "
            "(pip install 'dad-bot[llamacpp]') to use the llamacpp backend",
        )
    _ensure_dynamic_backends(llama_cpp)
    return llama_cpp


class _LlamaTokenizerWrapper:
    """Minimal tokenizer facade exposing ``encode`` over a loaded Llama model."""

    def __init__(self, llama: Any):
        self._llama = llama

    def encode(self, text: str) -> list[int]:
        return list(
            self._llama.tokenize(
                str(text or "").encode("utf-8"),
                add_bos=False,
                special=True,
            ),
        )


class LlamaCppModelAdapter(ModelPort):
    """Deterministic model port adapter backed by in-process llama.cpp.

    Unlike the Ollama adapter this owns the model lifecycle directly: GGUF
    files are loaded lazily on first use and all calls are serialized per
    model instance (llama.cpp contexts are not thread-safe).
    """

    def __init__(
        self,
        config: ModelConfig,
        *,
        model_path: str | None = None,
        embedding_model_path: str | None = None,
        n_ctx: int | None = None,
        n_threads: int | None = None,
        n_gpu_layers: int | None = None,
        model_runtime: Any = None,
    ):
        self.config = config
        self.model_runtime = model_runtime
        self.model_path = str(
            model_path or os.environ.get("DADBOT_LLAMACPP_MODEL_PATH", ""),
        ).strip()
        self.embedding_model_path = str(
            embedding_model_path or os.environ.get("DADBOT_LLAMACPP_EMBEDDING_MODEL_PATH", ""),
        ).strip()
        self.n_ctx = int(
            n_ctx
            if n_ctx is not None
            else os.environ.get("DADBOT_LLAMACPP_N_CTX", str(_DEFAULT_CONTEXT_TOKENS)),
        )
        raw_threads = (
            n_threads
            if n_threads is not None
            else str(os.environ.get("DADBOT_LLAMACPP_N_THREADS", "")).strip()
        )
        self.n_threads = int(raw_threads) if raw_threads else None
        self.n_gpu_layers = int(
            n_gpu_layers
            if n_gpu_layers is not None
            else os.environ.get("DADBOT_LLAMACPP_N_GPU_LAYERS", "0"),
        )
        self._llm: Any = None
        self._embedder: Any = None
        self._llm_lock = threading.Lock()
        self._embed_lock = threading.Lock()
        self._tokenizer: _LlamaTokenizerWrapper | None = None
        self._last_lock_normalized_output_hash: str | None = None

    # ------------------------------------------------------------------
    # Readiness / lifecycle
    # ------------------------------------------------------------------

    def ensure_ready(self) -> bool:
        """Report whether the configured GGUF chat model path is usable."""
        if not self.model_path:
            return False
        return Path(self.model_path).is_file()

    def _require_path(self, path: str, env_name: str) -> str:
        if not path:
            raise ModelCallError(
                f"No GGUF model configured; set {env_name} to a local .gguf file",
            )
        if not Path(path).is_file():
            raise ModelCallError(f"GGUF model file not found: {path}")
        return path

    def _chat_model(self) -> Any:
        if self._llm is None:
            llama_cpp = _load_llama_cpp()
            path = self._require_path(self.model_path, "DADBOT_LLAMACPP_MODEL_PATH")
            kwargs: dict[str, Any] = {
                "model_path": path,
                "n_ctx": self.n_ctx,
                "n_gpu_layers": self.n_gpu_layers,
                "verbose": False,
            }
            if self.n_threads:
                kwargs["n_threads"] = self.n_threads
            self._llm = llama_cpp.Llama(**kwargs)
        return self._llm

    def _embedding_model(self) -> Any:
        if self._embedder is None:
            llama_cpp = _load_llama_cpp()
            path = self._require_path(
                self.embedding_model_path,
                "DADBOT_LLAMACPP_EMBEDDING_MODEL_PATH",
            )
            kwargs: dict[str, Any] = {
                "model_path": path,
                "embedding": True,
                "verbose": False,
            }
            if self.n_threads:
                kwargs["n_threads"] = self.n_threads
            self._embedder = llama_cpp.Llama(**kwargs)
        return self._embedder

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    @staticmethod
    def _messages_hash(messages: list[dict[str, Any]]) -> str:
        normalized = [
            {
                "role": str(item.get("role") or ""),
                "content": str(item.get("content") or ""),
            }
            for item in list(messages or [])
            if isinstance(item, dict)
        ]
        return hashlib.sha256(
            json.dumps(normalized, sort_keys=True, ensure_ascii=True).encode("utf-8"),
        ).hexdigest()

    def _completion_kwargs(
        self,
        *,
        temperature: float | None,
        response_format: dict[str, Any] | None,
        options: dict[str, Any] | None,
        extra: dict[str, Any],
    ) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        merged_options: dict[str, Any] = {}
        if isinstance(options, dict):
            merged_options.update(options)
        for key, value in extra.items():
            if key in _OPTION_KEY_MAP and value is not None:
                merged_options[key] = value
        for key, value in merged_options.items():
            target = _OPTION_KEY_MAP.get(key)
            if target is not None and value is not None:
                resolved[target] = value
        if temperature is not None:
            resolved["temperature"] = temperature
        elif "temperature" not in resolved and self.config.temperature is not None:
            resolved["temperature"] = self.config.temperature
        if response_format:
            if isinstance(response_format, dict) and "type" in response_format:
                resolved["response_format"] = response_format
            else:
                resolved["response_format"] = {
                    "type": "json_object",
                    "schema": response_format,
                }
        return resolved

    @staticmethod
    def _normalized_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "role": str(item.get("role") or "user"),
                "content": str(item.get("content") or ""),
            }
            for item in list(messages or [])
            if isinstance(item, dict)
        ]

    def _generate_core(
        self,
        messages: list[dict[str, Any]],
        *,
        mode: str,
        model: str | None,
        temperature: float | None,
        response_format: dict[str, Any] | None,
        determinism_context: DeterminismContext | None,
        stream: bool,
        chunk_callback: Callable[[str], None] | None,
        purpose: str,
        kwargs: dict[str, Any],
    ) -> str:
        try:
            with ensure_execution_trace_root(
                operation="model_call",
                prompt=f"[model-port-generate{'-async' if mode == 'async' else ''}]",
                metadata={
                    "source": f"LlamaCppModelAdapter.generate{'_async' if mode == 'async' else ''}",
                    "mode": mode,
                },
                required=True,
            ):
                input_hash = self._messages_hash(messages)
                record_execution_step(
                    "model_call",
                    payload={
                        "mode": mode,
                        "provider": _PROVIDER,
                        "model": str(model or self.config.active_model or ""),
                        "purpose": str(purpose or "chat"),
                        "message_count": len(list(messages or [])),
                        "input_hash": input_hash,
                        "stream": bool(stream),
                    },
                    required=True,
                )
                options = kwargs.pop("options", None)
                completion_kwargs = self._completion_kwargs(
                    temperature=temperature,
                    response_format=response_format,
                    options=options if isinstance(options, dict) else None,
                    extra=kwargs,
                )
                with ModelGatewayScope.bind("ModelPort"):
                    llm = self._chat_model()
                    with self._llm_lock:
                        if stream:
                            chunks: list[str] = []
                            for chunk in llm.create_chat_completion(
                                messages=self._normalized_messages(messages),
                                stream=True,
                                **completion_kwargs,
                            ):
                                text = self._stream_chunk_text(chunk)
                                if not text:
                                    continue
                                chunks.append(text)
                                if chunk_callback is not None:
                                    chunk_callback(text)
                            raw_text = "".join(chunks)
                        else:
                            completion = llm.create_chat_completion(
                                messages=self._normalized_messages(messages),
                                stream=False,
                                **completion_kwargs,
                            )
                            raw_text = self._completion_text(completion)
                record_external_system_call(
                    operation="model_generation",
                    system=_PROVIDER,
                    request_payload={
                        "mode": mode,
                        "model": str(model or self.config.active_model or ""),
                        "purpose": str(purpose or "chat"),
                        "message_count": len(list(messages or [])),
                        "input_hash": input_hash,
                    },
                    response_payload={"status": "ok"},
                    status="ok",
                    source="model_adapter",
                    required=True,
                )
                normalized = self.normalize_output_for_lock(
                    raw_text,
                    determinism_context=determinism_context,
                )
                if determinism_context is not None and str(determinism_context.lock_hash or "").strip():
                    self._last_lock_normalized_output_hash = hashlib.sha256(
                        json.dumps(
                            {
                                "lock_hash": str(determinism_context.lock_hash),
                                "normalized_output": normalized,
                            },
                            sort_keys=True,
                            ensure_ascii=True,
                        ).encode("utf-8"),
                    ).hexdigest()
                record_execution_step(
                    "model_output",
                    payload={
                        "mode": mode,
                        "output_hash": hashlib.sha256(
                            normalized.encode("utf-8"),
                        ).hexdigest(),
                        "output_length": len(normalized),
                    },
                    required=True,
                )
                return normalized
        except ModelCallError:
            raise
        except Exception as exc:
            record_external_system_call(
                operation="model_generation",
                system=_PROVIDER,
                request_payload={
                    "mode": mode,
                    "model": str(model or self.config.active_model or ""),
                    "purpose": str(purpose or "chat"),
                },
                response_payload={"status": "error", "error": str(exc)},
                status="error",
                source="model_adapter",
                required=False,
            )
            raise ModelCallError(f"Generation failed: {exc}") from exc

    @staticmethod
    def _completion_text(completion: Any) -> str:
        if isinstance(completion, dict):
            choices = completion.get("choices") or []
            if choices and isinstance(choices[0], dict):
                message = choices[0].get("message") or {}
                if isinstance(message, dict):
                    return str(message.get("content") or "")
        return str(completion or "")

    @staticmethod
    def _stream_chunk_text(chunk: Any) -> str:
        if isinstance(chunk, dict):
            choices = chunk.get("choices") or []
            if choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                if isinstance(delta, dict):
                    return str(delta.get("content") or "")
        return ""

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        determinism_context: DeterminismContext | None = None,
        stream: bool = False,
        chunk_callback: Callable[[str], None] | None = None,
        purpose: str = "chat",
        **kwargs: Any,
    ) -> str:
        """Generate in-process via llama.cpp chat completion."""
        return self._generate_core(
            messages,
            mode="sync",
            model=model,
            temperature=temperature,
            response_format=response_format,
            determinism_context=determinism_context,
            stream=stream,
            chunk_callback=chunk_callback,
            purpose=purpose,
            kwargs=dict(kwargs),
        )

    async def generate_async(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        determinism_context: DeterminismContext | None = None,
        stream: bool = False,
        chunk_callback: Callable[[str], None] | None = None,
        purpose: str = "chat",
        **kwargs: Any,
    ) -> str:
        """Async variant; offloads the blocking llama.cpp call to a thread."""
        return await asyncio.to_thread(
            self._generate_core,
            messages,
            mode="async",
            model=model,
            temperature=temperature,
            response_format=response_format,
            determinism_context=determinism_context,
            stream=stream,
            chunk_callback=chunk_callback,
            purpose=purpose,
            kwargs=dict(kwargs),
        )

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    @staticmethod
    def _pooled_vector(value: Any) -> list[float]:
        """Return a single pooled vector; mean-pool token-level embeddings."""
        if not isinstance(value, list) or not value:
            raise ModelCallError("Embedding backend returned an invalid vector")
        if isinstance(value[0], (int, float)):
            return [float(item) for item in value]
        rows = [row for row in value if isinstance(row, list) and row]
        if not rows:
            raise ModelCallError("Embedding backend returned an invalid vector")
        width = len(rows[0])
        pooled = [0.0] * width
        for row in rows:
            for index in range(width):
                pooled[index] += float(row[index])
        return [item / len(rows) for item in pooled]

    def embed(
        self,
        texts: list[str],
        *,
        model: str | None = None,
        purpose: str = "semantic_retrieval",
    ) -> list[list[float]]:
        """Embed in-process via a GGUF embedding model."""
        inputs = [str(text) for text in list(texts or [])]
        try:
            embedder = self._embedding_model()
            with self._embed_lock:
                response = embedder.create_embedding(input=inputs)
            data = response.get("data") if isinstance(response, dict) else None
            if not isinstance(data, list) or len(data) != len(inputs):
                raise ModelCallError(
                    "Embedding backend returned a mismatched embedding count",
                )
            vectors = [
                self._pooled_vector(item.get("embedding") if isinstance(item, dict) else None)
                for item in data
            ]
            record_external_system_call(
                operation="embedding_generation",
                system=_PROVIDER,
                request_payload={
                    "model": str(model or self.embedding_model_path or ""),
                    "purpose": str(purpose or "semantic_retrieval"),
                    "text_count": len(inputs),
                },
                response_payload={
                    "status": "ok",
                    "vector_count": len(vectors),
                },
                status="ok",
                source="model_adapter",
                required=False,
            )
            return vectors
        except Exception as exc:
            record_external_system_call(
                operation="embedding_generation",
                system=_PROVIDER,
                request_payload={
                    "model": str(model or self.embedding_model_path or ""),
                    "purpose": str(purpose or "semantic_retrieval"),
                    "text_count": len(inputs),
                },
                response_payload={"status": "error", "error": str(exc)},
                status="error",
                source="model_adapter",
                required=False,
            )
            if isinstance(exc, ModelCallError):
                raise
            raise ModelCallError(f"Embedding failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------

    def estimate_token_count(self, text: str, *, model: str | None = None) -> int:
        """Estimate tokens via the loaded llama.cpp tokenizer or a heuristic."""
        if not text:
            return 0
        normalized = str(text)
        tokenizer = self.get_tokenizer(model)
        if tokenizer is not None:
            try:
                return max(1, len(tokenizer.encode(normalized)))
            except Exception:  # noqa: BLE001 - fall through to the heuristic
                pass
        chars_per_token = _FALLBACK_CHARS_PER_TOKEN
        estimator = getattr(self.model_runtime, "model_chars_per_token_estimate", None)
        if callable(estimator):
            try:
                chars_per_token = int(estimator(model or self.config.active_model))
            except Exception:  # noqa: BLE001 - heuristic fallback only
                chars_per_token = _FALLBACK_CHARS_PER_TOKEN
        chars_per_token = max(1, chars_per_token)
        return max(1, (len(normalized) + chars_per_token - 1) // chars_per_token)

    def initialize_tokenizer(self, model_name: str | None = None) -> None:
        """Load the chat model so its tokenizer becomes available."""
        self._tokenizer = _LlamaTokenizerWrapper(self._chat_model())

    def get_tokenizer(self, model_name: str | None = None) -> Any:
        """Return the tokenizer if the chat model is already loaded."""
        if self._tokenizer is None and self._llm is not None:
            self._tokenizer = _LlamaTokenizerWrapper(self._llm)
        return self._tokenizer
