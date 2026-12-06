# Four-Pillar Gap Audit

Date: 2026-12-06

Purpose: evaluate the four proposed pillars — orchestration engine, local
memory system, tool-use framework, embedded inference/voice — against what the
repository already implements, and identify the genuine gaps. Every claim below
cites the observed code. This audit respects the standing contract in
[AGENT_MEMORY_PLAN.md](./AGENT_MEMORY_PLAN.md): the ledger stays authoritative
and **no second agent or memory engine may be built**.

Verdict summary:

| Pillar | Status | Genuine gap |
| --- | --- | --- |
| 1. Orchestration engine | **Exists, certified** | ~~ModelPort bypasses~~ closed 2026-12-06 (image calls now routed through the port) |
| 2. Local memory system | **Exists, certified** | ~~Embeddings hard-depend on the external Ollama daemon~~ closed 2026-12-06 (provider-dispatched with explicit lock migration) |
| 3. Tool-use framework | **Exists (MCP server + client)** | Client config is Home Assistant–scoped; multi-server generalization optional |
| 4a. Embedded inference | ~~Missing~~ **Implemented 2026-12-06** | GGUF acceptance/quality evidence under the release gate still pending |
| 4b. Local voice | **Exists** | ~~UI-coupled STT~~ decoupled 2026-12-06 into [speech/stt.py](../dadbot/speech/stt.py) |

---

## Pillar 1 — Orchestration engine (Recall → Plan → Act → Generate → Store)

**Goal as stated:** a provider-agnostic loop managing the entire interaction.

**What exists.** The loop is implemented, test-certified, and already
provider-agnostic at the interface level:

- **Recall** — [AssistantRuntime](../dadbot/assistant_runtime.py) performs
  memory-first observation through the read-only `retrieve_context` bundle
  (default `record_access=False`).
- **Plan** — [AgentDriverLoop](../dadbot/runtime/agent_driver_loop.py)
  (`_prepare_turn`, plan validation, bounded turns, structured reflection).
- **Act** — `_dispatch_plan` dispatches through the kernel executor with
  canonical request/run identities and same-request tool replay.
- **Generate** — all canonical generation flows through the
  [ModelPort](../dadbot/runtime/model/model_call_port.py) ABC
  (`generate`, `generate_async`, `embed`, tokenizer surface), with
  determinism contexts and output normalization for locks.
- **Store** — [PersistenceService](../dadbot/services/persistence.py) records
  durable turn outcomes; [PostCommitWorker](../dadbot/services/post_commit_worker.py)
  performs idempotent, retried consolidation from an atomic outbox.
- Receipt-verified File-WAL loop resume, durable budgets, and goal-board
  persistence exist and passed the unfiltered release gate (4,812 passed,
  zero failures, 2026-11-13 per the plan document).

**Gaps.**

1. *Provider-agnostic in interface, single-provider in practice.* The only
   production adapter is
   [OllamaModelAdapter](../dadbot/runtime/model/ollama_model_adapter.py); the
   package docstring in [model/\_\_init\_\_.py](../dadbot/runtime/model/__init__.py)
   exports nothing else. Adding a second adapter is the designed extension
   point (see Pillar 4a).
2. *ModelPort bypasses.* Several side-channels call Ollama directly, skipping
   the port, its egress guard, and execution tracing:
   - `ollama.generate(...)` in [ui/interaction_controller.py](../dadbot/ui/interaction_controller.py) (line ~416)
   - `ollama.generate(...)` in [ui/preferences.py](../dadbot/ui/preferences.py) (line ~157)
   - `ollama.generate(...)` / `ollama.show(...)` in [managers/avatar.py](../dadbot/managers/avatar.py)
   These will break silently under any non-Ollama backend.

**Recommendation.** Do **not** rebuild. Close the bypasses by routing them
through the bot's `model_port`. Effort: small.

---

## Pillar 2 — Local memory system (embedded vector DB + embedding model)

**Goal as stated:** an embedded vector database and embedding model for
persistent semantic long-term memory.

**What exists.** Two embedded layers, both persistent and local:

1. **Canonical semantic index** —
   [SemanticIndexManager](../dadbot/memory/semantic_manager.py) owns a SQLite
   embedding cache plus an *embedding version lock* (tables
   `embedding_cache`, `embedding_version_lock`) so retrieval never drifts
   across embedding models. Index files are tenant-hashed
   (`dad_memory_semantic.tenant-….sqlite3`) and writes are fenced by
   [MemoryStorageBackend](../dadbot/memory/storage.py). Retrieval is
   revision-fenced and read-only by default.
2. **SovereignMemory** — [services/vector_memory.py](../dadbot/services/vector_memory.py)
   is an embedded ChromaDB `PersistentClient` store (core dependency in
   [pyproject.toml](../pyproject.toml)), initialized at boot
   ([registry.py](../dadbot/registry.py)) and surfaced via
   [memory_search_tool.py](../dadbot/tools/memory_search_tool.py) and
   [tool_memory_ingestion.py](../dadbot/core/tool_memory_ingestion.py).
   It embeds documents with ChromaDB's local in-process default
   (all-MiniLM-L6-v2 ONNX) — no external daemon.

**Gaps.**

1. *External embedding dependency on the canonical path.* `embed_texts` in
   [semantic_manager.py](../dadbot/memory/semantic_manager.py) calls
   `ollama.embed(model=candidate, ...)` directly (default candidate
   `nomic-embed-text` per [config_schema.py](../dadbot/config_schema.py)).
   If the Ollama daemon is down, canonical semantic memory degrades to cache
   hits only. This is the memory-side half of the Pillar 4a gap.
2. *Two embedding spaces.* SovereignMemory (MiniLM via Chroma) and the
   canonical index (nomic-embed-text via Ollama) are disjoint vector spaces
   with separate stores. This is tolerable but worth documenting as
   intentional, or consolidating once embeddings move in-process.
3. *Known quality boundary.* The plan records weak paraphrase performance
   with offline embeddings; live-model observation quality remains
   uncertified.

**Recommendation.** Do **not** build a new memory engine (contract). Replace
the `ollama.embed` call site with an embedding provider selected through the
model port / configuration, defaulting to an in-process GGUF embedding model
via `llama-cpp-python` (user-selected direction). The existing embedding
version lock already provides the safe migration mechanism: switching models
requires an explicit lock change and reindex, never silent drift. Effort:
moderate (adapter + reindex path + quality re-measurement against the
versioned synthetic profile).

---

## Pillar 3 — Tool-use framework (registry + execution environment, MCP)

**Goal as stated:** a tool registry and execution environment following a
standard like MCP.

**What exists.** This pillar is substantially complete and already MCP-shaped:

- **MCP server** — [local_mcp_server.py](../dadbot_system/local_mcp_server.py)
  exposes the bot's tools over MCP with:
  - manifest verification via per-tool schema SHA-256 digests
    ([mcp_security.py](../dadbot_system/mcp_security.py));
  - `MCPToolAuthority` scoped-token authorization per tool call;
  - `MCPToolVisibilityMiddleware` filtering `tools/list` / `resources/list`
    to each principal's allowlist;
  - 27 registered tools in `MCP_TOOL_BASE_SCOPES` (memory, reminders,
    calendar, email drafts, local state, browser, filesystem, research,
    executive tasks) with read/write base scopes.
- **Internal registry** — `Tool` ABC + `ToolRegistryDynamic`
  ([base/tool_base.py](../dadbot/base/tool_base.py)) with planner allowlists
  ([agentic/planner.py](../dadbot/agentic/planner.py)).
- **Execution environment** — tool dispatch runs inside the canonical turn
  with tenant/session identity, authority revalidation, and hash-only tool
  outcome summaries (per the driver loop and plan document).

**Gaps.**

1. *Single-server MCP client.* ~~Dad-Bot has no MCP client.~~ **Correction
   (2026-12-06):** a full MCP client already exists —
   [MCPToolClient](../dadbot/runtime/mcp/tool_client.py) (streamable HTTP via
   the `mcp` package) with schema-constrained plan validation, an explicit
   [approval service](../dadbot/runtime/mcp/approval_service.py), and a bounded
   tool loop. Its configuration is Home Assistant–specific
   (`DADBOT_HA_MCP_URL` / `DADBOT_HA_MCP_ALLOWED_TOOLS`); the remaining gap is
   only multi-server configuration, not the client itself.
2. *Proactivity allowlist.* The heartbeat's reflection plan has an empty tool
   allowlist; downstream tool enforcement (not just reflection policy) is an
   open verification item in the plan.

**Recommendation.** Do **not** rebuild the registry or the client. Optional
follow-on: generalize the existing client's configuration from the single
Home Assistant server to multiple named external servers, keeping the same
approval and allowlist authority. Effort: moderate; independent of
Pillars 2/4a.

---

## Pillar 4a — Embedded inference (`llama-cpp-python` replacing Ollama)

**Goal as stated:** replace the external Ollama service with an in-process
inference library.

**What exists.** Nothing in-process. `llama-cpp-python` appears nowhere in the
repository (source, [pyproject.toml](../pyproject.toml), or `uv.lock`). The
complete Ollama coupling surface is:

| Concern | Call sites |
| --- | --- |
| Chat generation (canonical) | `ModelPort.generate` → [RuntimeClientManager.call_llm](../dadbot/managers/runtime_client.py) → `ollama.Client().chat()` (sync/async/stream) |
| Embeddings (canonical memory) | `ollama.embed()` in [semantic_manager.py](../dadbot/memory/semantic_manager.py) |
| Model lifecycle | `ollama.list/pull/show` in [runtime_client.py](../dadbot/managers/runtime_client.py), [runtime_model.py](../dadbot/managers/runtime_model.py), [infrastructure/llm.py](../dadbot/infrastructure/llm.py), [ui/helpers.py](../dadbot/ui/helpers.py) |
| Readiness service | [RuntimeService.ensure_ollama_ready](../dadbot/services/runtime_service.py) via the second `OllamaModelAdapter` in [infrastructure/llm.py](../dadbot/infrastructure/llm.py) |
| Side-channel generation | [ui/interaction_controller.py](../dadbot/ui/interaction_controller.py), [ui/preferences.py](../dadbot/ui/preferences.py), [managers/avatar.py](../dadbot/managers/avatar.py) |
| Egress guard | `DADBOT_OLLAMA_BASE_URL` localhost enforcement in [ollama_model_adapter.py](../dadbot/runtime/model/ollama_model_adapter.py) |

**This is the one genuinely missing pillar.** The architecture anticipates it:
`ModelPort` is an explicit ABC whose docstring calls it "the deterministic LLM
and embedding boundary."

**Proposed shape (for decision, not yet implemented).**

1. `LlamaCppModelAdapter(ModelPort)` in `dadbot/runtime/model/`, loading GGUF
   chat and embedding models in-process; implements `generate`,
   `generate_async` (thread offload), `embed`, token estimation via the
   llama.cpp tokenizer, and `normalize_output_for_lock` identical to the
   Ollama adapter so determinism locks keep working.
2. Backend selection in configuration (e.g. `model_backend: ollama|llamacpp`,
   GGUF paths) wired where [boot_mixin.py](../dadbot/core/boot_mixin.py)
   currently constructs the Ollama adapter; `ollama` remains supported.
3. Lifecycle mapping: `list/pull/show` become local file discovery / no-op
   verification for the llama.cpp backend (no registry pulls).
4. Embeddings for canonical memory routed through the port (fixes Pillar 2
   gap 1) with an explicit embedding-version-lock migration and reindex.
5. Execution-trace `provider` fields become backend-accurate (`llamacpp`
   instead of hardcoded `"ollama"`); the egress guard becomes trivially
   satisfied (no network egress at all).

**Risks.** Windows native wheel/toolchain for `llama-cpp-python`; GGUF model
procurement and disk footprint; throughput vs. the Ollama server (no GPU
scheduling daemon); mandatory reindex when the embedding model changes; the
plan's release-gate discipline requires acceptance evidence, not just a green
unit lane. Effort: the largest of the four, but bounded to one adapter + one
embedding call site + config.

---

## Pillar 4b — Local voice pipeline

**Goal as stated:** formalize the local voice pipeline.

**What exists.** Voice is already fully local:

- **STT** — in-process `faster-whisper` (preferred) with `openai-whisper`
  fallback ([ui/media/stt.py](../dadbot/ui/media/stt.py)); optional deps in
  [pyproject.toml](../pyproject.toml).
- **TTS** — local Piper executable resolution and synthesis
  ([speech/tts.py](../dadbot/speech/tts.py), `piper-tts` dependency), plus
  manager/UI layers ([managers/tts.py](../dadbot/managers/tts.py),
  [ui/media/tts.py](../dadbot/ui/media/tts.py)).
- **Orchestration** — [VoiceTurnLoop](../dadbot/speech/voice_loop.py)
  (STT → canonical turn → TTS) and
  [voice_control_plane.py](../dadbot/ui/voice_control_plane.py).

**Gaps.** No external service to remove. The only formalization candidates:
STT lives under `dadbot/ui/media/` and imports Streamlit, so headless callers
cannot reuse it cleanly; moving transcription behind a UI-free service module
would decouple it. Effort: small, optional, independent.

---

## Recommended sequencing (pending approval)

**Implementation status (2026-12-06):** Phases A–C and the STT half of
Phase D are implemented and covered by targeted tests
([test_llamacpp_model_adapter.py](../tests/unit/test_llamacpp_model_adapter.py),
[test_semantic_embedding_backend.py](../tests/unit/test_semantic_embedding_backend.py),
[test_model_port_image_generation.py](../tests/unit/test_model_port_image_generation.py)).
The Phase C bypasses turned out to be *image generation* calls, closed by
adding an image surface to `ModelPort` (Ollama implements it; other backends
report unsupported and callers fall back). The MCP-client half of Phase D was
found to already exist (see the Pillar 3 correction above) and was not
duplicated. Full-suite release-gate evidence for these changes is still
pending per the repository's certification discipline.

**Real-GGUF smoke evidence (2026-12-06, i9-14900K, CPU-only):**
`llama-cpp-python` 0.3.38 (prebuilt CPU wheel; its single static
`ggml-cpu.dll` faulted with illegal-instruction on this CPU and was replaced
with official `llama.cpp` b12651 binaries — the exact vendored commit — whose
runtime-dispatched CPU backends the adapter now registers via
`ggml_backend_load_all_from_path`). With Qwen2.5-0.5B-Instruct q4_k_m and
nomic-embed-text-v1.5 Q8_0:

| Check | Result |
| --- | --- |
| Instructed generation | exact match, 0.7 s |
| Streaming | 16 chunks delivered through `chunk_callback` |
| Embeddings | 768-dim; paraphrase cosine 0.936 vs. unrelated 0.451 |
| Tokenizer | real llama.cpp token counts |

This is a smoke result, not release-gate certification.

**Full unfiltered suite (2026-12-06):** the first run recorded 5,001 tests
with **5 failures** (1,457 s), all of which reproduced identically on the
pre-change base commit `bae4b94e`: the ledger-bypass scan flagged the new
consolidation outbox's direct writes, three streamlit MCP continuation cases
hit `KeyError: 'tenant_id'` on `TENANT_MEMORY_COMMITTED` events, and the
observation corpus fingerprint drifted when the normalizer gained
`supporting_source_ids`. All three root causes were repaired (outbox writes
moved into the `ledger_writer` gateway; top-level `tenant_id` stamped on
tenant-memory events; corpus fingerprint re-pinned with rationale). The
rerun after the repairs passed clean: **5,001 tests, zero failures, zero
errors, 134 skipped/expected-failures in 1,516.5 s**, using the standard
isolated basetemp/TEMP procedure with no selectors or marker exclusions.

1. **Phase A — in-process inference adapter.** ✅
   [LlamaCppModelAdapter](../dadbot/runtime/model/llamacpp_model_adapter.py)
   (generate + embed + tokenizer), selected by `DADBOT_LLM_PROVIDER=llamacpp`
   with `DADBOT_LLAMACPP_MODEL_PATH` / `DADBOT_LLAMACPP_EMBEDDING_MODEL_PATH`;
   optional dependency extra `dad-bot[llamacpp]`; Ollama remains the default.
2. **Phase B — canonical embeddings through the port.** ✅ The direct
   `ollama.embed` call in [semantic_manager.py](../dadbot/memory/semantic_manager.py)
   now dispatches by provider; the embedding version lock blocks silent
   backend drift, and `migrate_embedding_version()` performs the explicit
   re-lock + full reindex.
3. **Phase C — close ModelPort bypasses.** ✅ Avatar/photo image generation in
   [avatar.py](../dadbot/managers/avatar.py),
   [interaction_controller.py](../dadbot/ui/interaction_controller.py), and
   [preferences.py](../dadbot/ui/preferences.py) now routes through
   `ModelPort.find_image_model` / `generate_image`; no UI module imports
   `ollama` directly anymore.
4. **Phase D (optional) — MCP client + voice decoupling.** ◐ STT is now
   UI-free in [speech/stt.py](../dadbot/speech/stt.py) (the Streamlit module
   is a thin cached wrapper). The MCP client already existed; multi-server
   generalization remains an open option.

Phases A–C each end with targeted tests plus the repository's release-gate
discipline before any capability claim, per
[AGENT_MEMORY_PLAN.md](./AGENT_MEMORY_PLAN.md).
