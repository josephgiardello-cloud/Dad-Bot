# Changelog

## 2026-12-06 - In-Process Inference Backend (llama.cpp)

- Repaired the five full-suite regressions introduced by the 2026-11-13
  hardening commit: consolidation-outbox ledger writes now live in the
  sanctioned `ledger_writer` gateway, `TENANT_MEMORY_COMMITTED` events carry
  top-level `tenant_id`, and the observation corpus fingerprint was re-pinned
  after the normalizer added `supporting_source_ids`. The full unfiltered
  suite then passed clean: 5,001 tests, zero failures, 134 skipped/xfail.

- Added `LlamaCppModelAdapter`, an in-process GGUF `ModelPort` backend
  (generate, async generate, streaming, embeddings, tokenizer) selected with
  `DADBOT_LLM_PROVIDER=llamacpp` plus `DADBOT_LLAMACPP_MODEL_PATH` /
  `DADBOT_LLAMACPP_EMBEDDING_MODEL_PATH`; installable via the new optional
  extra `dad-bot[llamacpp]`. Ollama remains the default provider.
- Canonical semantic-memory embeddings now dispatch by provider: non-Ollama
  providers route through the model port. The embedding version lock blocks
  silent backend drift; `migrate_embedding_version()` performs the explicit
  re-lock and full semantic reindex.
- Added an image surface to `ModelPort` (`find_image_model`,
  `generate_image`); avatar and photo generation in the UI and avatar manager
  now route through the port instead of calling `ollama` directly. Backends
  without image support report unsupported and callers fall back.
- Readiness checks are provider-aware: non-daemon backends validate their
  configured GGUF file instead of probing the Ollama daemon.
- The llamacpp adapter registers dynamically-built ggml backends
  (`ggml_backend_load_all_from_path`) so official llama.cpp binary layouts
  with runtime CPU dispatch work; static wheel builds are an unaffected no-op.
- Extracted a UI-free speech-to-text service (`dadbot/speech/stt.py`); the
  Streamlit module is now a thin cached wrapper over it.
- Recorded a four-pillar gap audit (`docs/PILLAR_GAP_AUDIT.md`), including the
  correction that an MCP client (Home Assistant–scoped) already exists.

## 2026-04-26 - Phase 4 Closure

- Hardened delegation safety: depth guard propagation, capped sub-task fan-out, and explicit arbitration log events.
- Added per-turn blackboard determinism guarantees: seed/final fingerprints included in determinism metadata and session state snapshots.
- Added delegation visibility in normal replies with concise summary text (for non-debug UX).
- Improved sub-task error propagation with user-friendly failure strings and failure counts in arbitration metadata.
- Expanded property verification suite:
  - parallel vs sequential timing proof
  - depth-guard flag assertion
  - final-reply delegation summary assertion
  - sub-task failure propagation assertion
  - blackboard fingerprint determinism assertion
- Added configuration knobs for property-suite replay/memory-layer turn counts.
- Validation completed:
  - Fast certification gate (50/50/30/10): PASS, 100/100
  - Property verification suite: 19 passed, 0 failed
