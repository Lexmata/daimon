# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.26.0] - 2026-12-29

### Changed

- `rusqlite` 0.41, and `opentelemetry`, `opentelemetry_sdk` and
  `opentelemetry-otlp` 0.33 with `tracing-opentelemetry` 0.34.
- The `nats` feature no longer enables `async-nats/nkeys`, which pulls in
  `curve25519-dalek` 4 (RUSTSEC-2026-0620, no compatible fix). Daimon itself
  only connects by URL. A crate that passes its own store and signs in with
  NKey or JWT credentials must enable `nkeys` on its own `async-nats`
  dependency.

### Fixed

- **Dependency advisories:** updated `libsqlite3-sys`, `hickory-*`, `rustls`,
  `rustls-webpki`, `webpki-roots`, `webpki-root-certs`, `quinn-proto`,
  `quinn-udp`, `tokio`, `url`, `serde_json`, `pulldown-cmark`, `rustix`,
  `ctutils` and `event-listener` to patched releases.
- **Documentation site:** updated Astro and its transitive packages past their
  open advisories.

## [0.25.0] - 2026-09-13

### Added

- **Inter-session communication:** a first-class messaging layer that lets
  independent, concurrently-running agent sessions exchange messages —
  distinct from the `distributed` layer, which hands stateless work to a
  worker pool. New `daimon::session` module (re-exporting the core
  `daimon_core::session` traits and types):
  - `SessionId` and `SessionMessage` (directed and broadcast), the
    `SessionBus` trait plus its object-safe `ErasedSessionBus` mirror,
    `SessionReceiver`/`ReceiverStream`, and the `SharedSessionBus` alias,
    following the same erased-trait/RPITIT conventions as `distributed`.
  - `InProcessSessionBus`, backed by one bounded `tokio::mpsc` FIFO mailbox
    per session. Directed `send` queues behind a session's in-progress work,
    delivers in order, and applies backpressure when a busy session falls
    behind (lossless). `broadcast` is best-effort fire-and-fan-out via
    per-recipient `try_send`, skipping (and logging) a full or closed mailbox
    so one stuck session never stalls the fan-out. A session's mailbox is
    single-consumer: re-subscribing retires the previous receiver.
  - `SendMessageTool`, which exposes send/broadcast to a running agent.
  - `DaimonError::InvalidSessionMessage` for a directed `send` with no
    recipient (additive to the `#[non_exhaustive]` error enum).

### Fixed

- **Dependency advisories:** bumped `h2` (RUSTSEC-2026-0258, unbounded empty
  DATA frames) and the yanked `chacha20` patch release via lockfile update.

## [0.24.0] - 2026-07-25

### Added

- **Dynamic model routing:** `ModelRouter` scores each ReAct iteration's
  difficulty and routes the model call to the cheapest competent registered
  model, escalating to higher tiers on provider failure. New
  `daimon::routing` module (`ModelTier`, `TaskScorer` with
  `HeuristicScorer`/`LlmScorer`, `ModelCost`, `ModelRegistration`,
  `TierBands`, `RouteDecision`), `AgentBuilder::router`,
  `AgentHook::on_route_decision`, and `AgentResponse::route_decisions`
  (additive field — technically breaking for downstream `AgentResponse`
  literal construction). `ErasedAgentHook` gains a required method
  `on_route_decision_erased`; direct implementors of that public trait
  (rather than of `AgentHook`) must add it.

- **LlmScorer privacy & safety knobs:** `LlmScorer::metadata_only`
  withholds message content from the judge; `LlmScorer::with_redaction`
  rewrites the snapshot before sending; `LlmScorer::with_heuristic_blend`
  clamps the judge's score within a band of the deterministic heuristic
  score as a prompt-injection mitigation. Metadata-only mode takes
  precedence when both are set.

- **Provider-group labels:** `ModelRouterBuilder::register_grouped` /
  `register_grouped_with_cost` attach a provider-group label to a
  registration. Escalation from a grouped registration stays within the
  same group, keeping replayed request data contained within the provider
  boundary. Unlabeled registrations are excluded from grouped escalation.

- **RouteDecision serde:** `RouteDecision` implements `Serialize`/
  `Deserialize` and is persisted in `CheckpointState::route_decisions`
  for cross-process resume. The serialization format is locked with
  `#[serde(deny_unknown_fields)]`.

## [Unreleased]

- **TierBands validation:** `ModelRouterBuilder::build()` rejects
  inverted or out-of-range tier bands with a `Builder` error, catching
  configuration errors at construction time rather than silently routing
  to unexpected tiers.

- **Non-finite score guard:** `ModelRouter::route()` replaces non-finite
  (NaN, Inf) scorer output with the fallback difficulty instead of
  routing via a corrupted score.

### Changed

- **`ModelRegistration` is crate-private** — previously public but never
  intended for direct use. Registry interaction goes through
  `ModelRouterBuilder` methods.

## [0.23.0] - 2026-07-22

### Added

- **OpenRouter provider:** new `daimon-provider-openrouter` crate behind the
  `openrouter` feature (also in `full`). `OpenRouter` implements `Model`
  against OpenRouter's OpenAI-compatible Chat Completions API — one API key
  (`OPENROUTER_API_KEY`) for hundreds of models in `vendor/model` form
  (e.g. `openai/gpt-4o`, `anthropic/claude-sonnet-4`). Supports streaming,
  tool calls, retries with exponential backoff, `with_response_format`,
  `with_parallel_tool_calls`, and the `HTTP-Referer`/`X-Title` attribution
  headers via `with_site_url`/`with_app_name`. Facade re-export at
  `daimon::model::openrouter`; new `openrouter_agent` example.

## [0.22.3] - 2026-07-22

### Changed

- **Dependency updates:** `jsonschema` 0.47 → 0.48, `async-nats` 0.49 → 0.50,
  `tokio-tungstenite` 0.29 → 0.30, `syn` 2 → 3.
- **Docs site rewritten in Astro:** the Angular 21 SSG docs site has been
  replaced with a zero-client-JS Astro build. Landing page, docs pages, and
  sidebar navigation are now fully static; markdown is sourced from the
  repo-root `docs/` directory via Astro content collections.

## [0.22.2] - 2026-07-22

### Added

- **Borrowing history access:** `Memory::with_messages` runs a visitor
  closure over the stored messages without handing out an owned copy. It is
  default-implemented in terms of `get_messages` (one full clone), so
  existing `Memory` implementors keep compiling unchanged;
  `SlidingWindowMemory` and `TokenWindowMemory` override it to borrow their
  storage under the lock, and `TieredMemory` forwards to its conversation
  sub-memory, so read-only consumers (serializing history to disk, measuring
  it, rendering it) no longer pay an O(history) deep copy per call.
  `ErasedMemory::with_messages_erased` is the object-safe counterpart
  (callers return values by writing into captured locals), also
  default-implemented, and routed through `Memory::with_messages` by the
  blanket impl so overriding backends keep their no-clone path through
  `SharedMemory`. `SummaryMemory`, `SqliteMemory`, and `RedisMemory`
  deliberately stay on the default: their `get_messages` composes or
  performs IO rather than returning a copy of borrowed storage. Additive
  only — no existing API changes.

## [0.22.1] - 2026-07-21

### Added

- **Orderly MCP shutdown for embedders:** `McpToolBridge::close()` closes the
  bridge's underlying transport (e.g. reaping a stdio server's child process
  at application exit) instead of relying on process teardown, and
  `McpToolBridge::transport()` exposes the shared transport `Arc` so callers
  holding many bridges can deduplicate by `Arc::ptr_eq` and close each server
  connection exactly once. The built-in transports tolerate repeated
  `close()` calls, so per-bridge closing is safe, just redundant. Additive
  only — no existing API changes.

## [0.22.0] - 2026-07-12

### Changed

- **A2A feature gate (DAIM-27):**
  - **Breaking:** `daimon::a2a` (the whole module — `client`, `server`, and
    `types` submodules included) now requires its own `a2a` Cargo feature
    (or `full`) to be enabled. Previously the module was only reachable
    because it happened to be pulled in transitively by unrelated features
    (`openai`, `anthropic`, `ollama`, `mcp`) via a shared `dep:reqwest`
    gate, so a build enabling none of those four would silently drop
    `a2a` entirely while still compiling everything else — a
    silent-partial-compile bug, not a documented feature boundary.
    Consumers using `A2aClient`/`A2aHandler` who were not already on one
    of those four features must add `features = ["a2a"]` (or `"full"`)
    to their `Cargo.toml` dependency on `daimon`.
- **Local provider retry/timeout hardening (DAIM-33), following on from
  DAIM-26:**
  - **Behavior change (from DAIM-26, previously undocumented):** malformed
    tool-call argument JSON returned by a local model now surfaces as an
    `Err(DaimonError::Model(...))` from `daimon-provider-local`'s chat
    providers instead of silently becoming `null` arguments.
  - **Behavior change (from DAIM-26, previously undocumented):** non-streaming
    requests get a default 120s whole-request timeout and up to 3 retries
    with jittered backoff on 429/5xx responses; streaming requests are
    exempt from the whole-request timeout (a healthy SSE stream must not be
    aborted mid-body). Both are configurable via `with_timeout`/
    `with_max_retries` on every local provider.
  - Retry now also covers connection-level failures — connection
    refused/reset, DNS failure, client-side timeout — not just HTTP-status
    failures. Previously `reqwest::Error` from `send()` bypassed retry
    entirely via `?`, so the dominant local-server failure modes (server
    still loading, connection refused) got zero retries.
  - The streaming handshake (the `send()` call up to response headers) now
    has its own 30s bound, distinct from the intentionally-unbounded body
    stream — previously nothing but the 10s TCP connect timeout guarded
    against a server that accepts the connection and then never responds.
  - Sending an API key over a plaintext `http://` base URL is now a hard
    `DaimonError::Builder` error by default instead of a warn-and-send;
    opt back in per-provider with the new `.allow_plaintext_api_key()`
    builder method for genuinely local, unauthenticated-but-keyed servers.
- **Provider crate extraction (DAIM-30):** `OpenAi`/`OpenAiEmbedding` and
  `Anthropic` moved out of the `daimon` facade into new standalone crates,
  `daimon-provider-openai` and `daimon-provider-anthropic`, matching the
  structure already used by `daimon-provider-gemini`, `daimon-provider-azure`,
  `daimon-provider-bedrock`, and `daimon-provider-local`. This closes the gap
  where `openai.rs`/`anthropic.rs` were the last two providers implemented
  directly in-facade (gated by `dep:reqwest`) instead of as their own crates,
  which had already caused real duplication — `daimon-provider-local`'s
  `openai_compat.rs` independently reimplements the OpenAI Chat Completions
  wire format with drifted timeout constants. All existing
  `daimon::model::openai::*`, `daimon::model::openai_embed::*`, and
  `daimon::model::anthropic::*` re-export paths are preserved — no consumer
  changes required.
- **Memory tier hardening (DAIM-29):**
  - **Breaking:** `ScoredDocument` (returned by `VectorStore::query`) gains a
    required `id: String` field, and `ScoredDocument::new` gains a leading
    `id: impl Into<String>` parameter. Every built-in `VectorStore` backend
    (in-memory, pgvector, OpenSearch) already had the real record id in hand
    at the point it constructed a `ScoredDocument` and simply never threaded
    it through, so `VectorArchivalMemory::search()` results could never be
    passed to `delete()` — the id had been fabricated as `format!("result-{i}")`.
    External `VectorStore` implementors, and any caller constructing
    `ScoredDocument` directly, must now pass the backend's real id as the
    first argument (or populate the new `id` field).
  - `CoreMemory::render()`'s header-injection escaping (`escape_headers`)
    now recognizes Markdown ATX headers indented by up to 3 spaces, matching
    CommonMark's own tolerance, instead of only an exact column-0 `#`. A
    stored block `value` containing a line like `"  ## persona"` previously
    slipped through unescaped and could still be read as a real header
    boundary by a lenient-Markdown-parsing LLM; 4+ leading spaces (an
    indented code block, not a header) remain untouched.

### Fixed

- **`SqliteArchivalMemory`/`SqliteEpisodicMemory` id collisions (DAIM-32,
  follow-up to DAIM-25):** ids are now derived from a real `INTEGER PRIMARY
  KEY AUTOINCREMENT` sequence column (`seq`) instead of the table's plain
  rowid. Plain SQLite rowids are recomputed as `max(existing rowid) + 1`
  from current table contents, so deleting the row holding the current max
  rowid made the very next insert reuse that exact rowid — and therefore
  mint the exact same id string — even after DAIM-25's fix moved id
  derivation out of an in-process counter. `AUTOINCREMENT` tracks a
  persisted high-water mark (`sqlite_sequence`) that never goes backwards,
  closing the collision on restart, across concurrent instances, *and*
  after delete+reinsert. Databases created before this fix are not migrated
  automatically (`CREATE TABLE IF NOT EXISTS` leaves their schema as-is);
  such files may already contain duplicate ids from the earlier bug and
  need manual deduplication — attempting to reuse one now fails loudly with
  a diagnostic pointing at the fix, instead of an opaque SQLite constraint
  error.
- **`SqliteArchivalMemory::delete()`/`SqliteEpisodicMemory` deletes are now
  session-scoped:** previously any session could delete any row by id
  (`DELETE FROM archival_facts WHERE id = ?1`, no `session_id` filter); a
  delete from a different session's handle no longer succeeds.

## [0.21.0] - 2026-07-11

### Added

- **Local model providers (DAIM-22):** new `daimon-provider-local` crate
  consolidates every locally-hosted model runtime: `Ollama` (moved from the
  facade, unchanged behavior), `LlamaCpp` (absorbed from
  `daimon-provider-llamacpp`), new `LlamaRs` (targets
  [llama-rs](https://github.com/Lexmata/llama-rs)'s OpenAI-compatible
  server), and new `OpenAiCompatible` (any other OpenAI-compatible local
  server — vLLM, LM Studio, llamafile, LocalAI). `LlamaCpp`, `LlamaRs`, and
  `OpenAiCompatible` share one HTTP client core (`openai_compat`) for
  request shaping, SSE parsing, retry, and error surfacing; llama.cpp's
  `content_filter` finish reason now maps to `StopReason::ContentFiltered`
  like the other providers (previously unmapped). New features: `llamars`,
  `local` (all four at once). `daimon-provider-llamacpp` is deprecated in
  favor of `daimon-provider-local`; its old public items are re-exported
  with a `#[deprecated]` note for one release.
- **Tiered memory subsystems (DAIM-23):** additive, non-breaking extension
  of the memory model beyond the linear conversation log, generalizing the
  MemGPT/Letta-style tiered memory pattern:
  - `CoreMemory` (`daimon_core::core_memory`): a small, bounded,
    always-in-context set of labeled, editable blocks (persona, user
    preferences) rendered into a system prompt via `render()`/`render_erased()`.
    Built-ins: `InMemoryCoreMemory`, `SqliteCoreMemory` (feature = "sqlite").
  - `ArchivalMemory` (`daimon_core::archival_memory`): explicit write/search
    over long-term facts, decoupled from the turn-by-turn conversation log —
    facts are retrieved by relevance, not recency. Built-ins:
    `InMemoryArchivalMemory` (lexical substring scoring, no extra deps),
    `VectorArchivalMemory<V, E>` (adapts any existing `VectorStore` +
    `EmbeddingModel` for semantic search, reusing the RAG stack instead of
    duplicating it), `SqliteArchivalMemory` (FTS5, feature = "sqlite").
  - `EpisodicMemory` (`daimon_core::episodic_memory`): a structured,
    timestamped event log distinct from chat messages, queryable by event
    type and time range via `EpisodicQuery`. Built-ins:
    `InMemoryEpisodicMemory`, `SqliteEpisodicMemory` (feature = "sqlite").
  - `TieredMemory` composes a conversation `Memory` with optional core,
    archival, and episodic tiers behind one type. It implements `Memory`
    itself (delegating to the conversation tier) for drop-in use with
    `AgentBuilder::memory()`, while exposing `core()`/`archival()`/`episodic()`
    accessors and `system_prompt_block()` for consumers that want the richer
    APIs directly. `Memory::clear()` on `TieredMemory` only clears the
    conversation tier — archival facts and episodic events are long-term by
    design.
  - All three new traits follow the existing `Memory`/`VectorStore`
    conventions: object-safe `Erased*` wrappers, `Shared*` `Arc` aliases,
    and `daimon_core::error::Result` throughout.
  - Not included: a knowledge-graph memory tier (no existing graph primitive
    in daimon to build on, and a correct implementation is a large project
    in its own right) and an LLM-driven archival consolidation job (the
    conversation-side `SummaryMemory` already covers the analogous
    LLM-summarization need; `ArchivalMemory` is a natural composition target
    for a future consolidation job, but building the job itself is left for
    later).
  - The existing `Memory` trait, its built-in implementations
    (`SlidingWindowMemory`, `TokenWindowMemory`, `SummaryMemory`,
    `SqliteMemory`, `RedisMemory`), and the `VectorStore` trait are
    unchanged.

## [0.20.0] - 2026-07-11

> Version 0.19.0 is skipped: a stale facade-only `daimon@0.19.0` was
> published to crates.io ahead of this release and versions are immutable.

### Added

- **CI & test coverage (DAIM-15):** CI now tests and lints the whole
  workspace (member-crate tests previously never ran in CI), compiles every
  root-crate feature in isolation via `cargo hack --each-feature`, checks
  all examples instead of four, builds workspace rustdoc, and gates
  coverage on full-feature builds (≥80%; the old 84% gate measured
  `--no-default-features` code only). New `tests/broker_contract.rs`
  runs an identical submit/receive/complete/fail/idle contract against
  `InProcessBroker` unconditionally and against live Redis/NATS/RabbitMQ
  behind `#[ignore]` — the class of bug where broker `None` semantics
  diverged now has a pinning suite.
- **llama.cpp provider (DAIM-17):** new `daimon-provider-llamacpp` crate
  (feature `llamacpp`, included in `full`) targeting a running `llama-server`
  over its OpenAI-compatible `/v1/chat/completions` and `/v1/embeddings`
  endpoints. `LlamaCpp` implements `Model` (sync + SSE streaming, tool
  calling via `--jinja` templates) with llama.cpp-native sampling extras
  (`grammar`, `json_schema`, `min_p`, `top_k`, `repeat_penalty`,
  `cache_prompt`); `LlamaCppEmbedding` implements `EmbeddingModel`. Server
  error bodies are surfaced verbatim so grammar/template failures are
  diagnosable. Re-exported as `daimon::model::llamacpp`.

### Changed

- **Performance cleanups (DAIM-19):**
  - In-memory vector stores (`InMemoryVectorStore`,
    `InMemoryVectorStoreBackend`) precompute entry norms at insert and
    partition the top-k to the front instead of fully sorting every entry per
    query — O(n + k log k) instead of O(n log n), with only a dot product
    paid per entry.
  - `PromptTemplate` renders in a single pass instead of one full-string
    `replace` per variable. Substituted values are now inserted verbatim:
    the old loop could re-expand a placeholder appearing inside an earlier
    substitution, with the result depending on `HashMap` iteration order.
  - **Breaking:** `Scorer::Regex` now carries a `CompiledRegex` (compiled
    once at construction) instead of a `String`. `Scorer::Regex(s.into())`
    and `EvalScenario::expect_regex` keep working; an invalid pattern still
    scores `false` on every evaluation.
  - **Breaking:** `Memory::add_message` (and `ErasedMemory::
    add_message_erased`) now take `&Message` instead of `Message`. The agent
    runner keeps every message it persists, so passing by value forced a
    deep clone per ReAct iteration; serializing backends (Redis, SQLite)
    never needed ownership at all, and the in-memory backends clone
    internally. Implementors change the signature and add one `.clone()`
    where they store; callers drop their clones.
  - pgvector statements go through deadpool's per-connection
    `prepare_cached`, so the constant upsert/query/delete/count SQL is
    parsed and planned once per pooled connection instead of per call.
  - Docs site: dropped the unused `provideHttpClient` provider (the app uses
    native `fetch`), swapped `FontAwesomeModule` for the standalone
    `FaIconComponent` in header/sidebar, and removed the never-imported
    `@angular/forms` dependency.
- **Core (DAIM-16):** `Memory`, `ErasedMemory`, `SharedMemory`, `Tool`,
  `ErasedTool`, `SharedTool`, `ToolOutput`, `ToolChoice`, `ToolRetryPolicy`,
  and `BackoffStrategy` moved from the `daimon` facade into `daimon-core` so
  provider crates can implement them (groundwork for the Bedrock AgentCore
  integration). All existing `daimon::memory::*` and `daimon::tool::*` paths
  are preserved via re-exports — no consumer changes required.
- **Performance (DAIM-18):**
  - `LineBuffer` (shared by every streaming provider) splits lines with a
    cursor instead of draining per line — per-chunk work is now linear and
    each line costs one allocation instead of two; the anthropic and
    llama.cpp SSE parsers additionally reuse one event buffer across the
    stream instead of allocating a `Vec` per token.
  - `VectorStore` gains `upsert_many` (default: loop `upsert`); knowledge-base
    ingest batches through it, pgvector overrides it with chunked multi-row
    `INSERT ... ON CONFLICT`, and OpenSearch with a single `_bulk` request —
    N-document ingest drops from N roundtrips to one (or a few chunks).
  - `RedisBroker` and `RedisCheckpoint` reuse a `ConnectionManager` instead of
    opening a TCP connection per operation (`BRPOP` polling gets a dedicated
    connection so the blocking wait can't stall other commands), and the
    broker's submit/complete write pairs are atomic single-roundtrip
    pipelines.
  - `RedisMemory::get_messages` reads only the tail appended since the last
    call (with full refetch if the list shrinks externally) instead of
    re-transferring and re-parsing the whole history every iteration.
  - `InProcessBroker` retains at most 1024 terminal task statuses (oldest
    evicted; evicted ids read as `Pending`) instead of growing without bound.
  - `EvalRunner` actually honors `concurrency`: scenario chunks and
    per-scenario scorers are polled with `join_all` instead of being awaited
    serially.
  - All chat providers apply a 10s connect timeout (dead upstreams fail fast;
    streaming generations remain unbounded). Embedding clients (`openai`,
    `ollama`, `gemini`, `azure`) get a 60s default request timeout, a connect
    timeout, and a `with_timeout` builder — previously they could hang
    forever with no way to configure a bound.
  - Docs site: highlight.js now bundles only the grammars the docs use
    (~200 kB gzipped smaller docs chunk).

### Fixed

- **Providers (DAIM-9):**
  - **Gemini multi-turn tool use works.** Synthetic tool-call ids are now
    `gemini_{seq}_{name}` and `functionResponse.name` resolves back to the
    real function name (previously the synthetic id was sent verbatim and
    Gemini rejected or misattributed the response); parallel calls to the
    same function get distinct ids in both streaming and non-streaming
    paths.
  - Safety terminations stop masquerading as normal completions: Gemini
    SAFETY/RECITATION/prompt-block, Anthropic `refusal`/`pause_turn`,
    OpenAI/Azure `content_filter`, and Bedrock guardrail interventions map
    to `StopReason::ContentFiltered`/`Refusal`/`PauseTurn` (non-streaming)
    or an in-band stream error before `Done` (streaming).
  - The Gemini API key moved from the `?key=` query parameter to the
    `x-goog-api-key` header — reqwest error strings include the full URL,
    so any transport error was logging the live key.
  - Default HTTP timeouts everywhere: chat `generate` gets a 120s
    per-request default (connect timeout 30s; SSE streams deliberately get
    no whole-request deadline), embeddings/queue clients get 60s/30s with
    `with_timeout` builders.
  - OpenAI/Azure streaming: real `call_…` tool ids are used when present
    (previously the chunk index), `ToolCallEnd` is emitted, `finish_reason`
    is honored, and the duplicated SSE parsing is extracted into tested
    handlers; malformed tool arguments surface an error instead of
    silently becoming `null`. OpenAI sends `max_completion_tokens`.
  - Anthropic: obsolete `prompt-caching-2024-07-31` beta header removed
    (caching is GA), mid-stream `error` events surface instead of being
    dropped, `message_delta` stop reasons are handled, and the client gains
    a redacting `Debug` impl.
  - Bedrock: retryability is classified via typed AWS error codes instead
    of string-matching `Display` output (real throttling errors were not
    retried), backoff uses the shared jittered helper, and the seven
    `.build().expect(...)` panics in the request path are proper errors.
  - Embeddings: OpenAI/Azure `with_dimensions()` is actually sent to the
    API (previously vectors came back full-size while `dimensions()`
    reported the truncated size); Bedrock errors on non-numeric embedding
    elements instead of returning silently short vectors; all embedding
    clients retry transient failures like their chat siblings.
  - Ollama tool-call ids no longer collide across turns, and tool messages
    carry `tool_name` for newer Ollama versions.
  - Deprecated `claude-sonnet-4-20250514` model ids in docs, tests, and
    examples replaced with current-generation ids.
- **Cleanups (DAIM-14):**
  - `HotSwapAgent` no longer holds its lock across the whole ReAct loop —
    prompts run on an `Arc` snapshot, so a swap never waits for in-flight
    prompts (which finish on the old agent, now documented) and new prompts
    never stall behind a queued writer. `add_tool` pre-warms the registry
    caches on the swapped-in agent.
  - The tool registry's spec cache actually caches for `&self` callers, and
    `validate_input` on an unregistered tool reports an error instead of
    silently passing validation.
  - DAG and graph parallel-branch merges are deterministic (registration /
    declaration order, later wins — documented) instead of last-writer-wins
    in completion order; a DAG branch selecting a non-successor and a graph
    fan-out branch returning a non-`Continue` outcome are now descriptive
    errors instead of silent no-ops.
  - Workflow `.edge(a, b, &[])` now maps zero fields (previously it silently
    behaved like `edge_passthrough`), and builds fail on nodes unreachable
    from START.
  - The HTTP agent server's SSE events are serialized via
    `SerializableStreamEvent` JSON instead of Rust `Debug` strings, and
    `serve()` warns when starting without an API key.
  - `DaimonError` gains a `Storage { transient }` variant; file and NATS KV
    checkpoint errors are classified so callers can make retry decisions.
- **Cost tracking (DAIM-13):**
  - Costs are recorded against the provider's real model id instead of the
    literal `"default"`, which made every per-model pricing row unreachable.
    `Model` gains a defaulted `model_id()` method (non-breaking) that all
    bundled providers override.
  - The Anthropic pricing table was a model generation stale (Claude-3-era
    Opus/Haiku rates); it now carries Fable/Mythos 5 ($10/$50), Opus 4.x
    ($5/$25), Haiku 4.5 ($1/$5), and keeps legacy Claude 3 rates for
    3.x model ids.
  - The streaming usage estimate now counts tool-call argument payloads in
    both directions instead of only message text, removing a systematic
    under-estimate on tool-heavy runs.
- **Agent core (DAIM-8, breaking):**
  - Output guardrails now run *before* the final assistant message is
    persisted in the non-streaming path, matching the streaming path:
    blocked text never reaches memory, transformed text is what gets
    persisted (and what resumable checkpoints store). The redundant
    post-loop guardrail pass is gone.
  - `HandoffNetwork::run` no longer bypasses per-agent controls: entry-agent
    input guardrails, per-agent output guardrails, per-agent budgets, and
    the runner's full tool middleware/validation/retry path all apply.
    Handing off to an agent without a system prompt removes the previous
    agent's system message; assistant text alongside tool calls is
    preserved; a hallucinated `transfer_to_*` target returns a tool error
    instead of aborting the run; genuine tools named `transfer_to_*` are no
    longer hijacked.
  - One panicked parallel tool task no longer aborts its in-flight
    siblings and mislabels their results.
  - Concurrent `prompt()` calls use per-run cost trackers; they previously
    reset the shared tracker and under-enforced `max_budget`.
  - Streamed tool-call arguments that fail JSON parsing surface a parse
    error to the model instead of executing the tool with `{}`.
  - Tool-call middleware `ShortCircuit` values are used as the tool result
    instead of a fixed placeholder string.
  - `prompt_with_messages` persists the caller's messages to memory so the
    next prompt's history isn't missing its own question.
  - Resuming a run already at `max_iterations` fails immediately instead of
    burning one model call per resume.
  - `AgentBuilder`/`ForkBuilder` surface duplicate tool registrations from
    `build()` instead of silently dropping the second tool
    (`ForkBuilder::build` now returns `Result`).
  - `StopReason` is `#[non_exhaustive]` and gains `Refusal`,
    `ContentFiltered`, and `PauseTurn` variants so provider safety stops
    can stop masquerading as normal completions.
- **Distributed (DAIM-10):**
  - Workers no longer exit permanently the first time a Redis or NATS queue
    is idle. `TaskBroker` gains `none_means_closed()` so polling brokers'
    empty polls are retried while `InProcessBroker`'s channel closure (and
    AMQP consumer cancellation) still terminate the worker. `InProcessBroker`
    gains an explicit `close()`.
  - The NATS broker writes task result/status to KV *before* acking the
    JetStream message; a crash mid-completion no longer loses the task with
    its status stuck at `running`.
  - The AMQP broker sets `basic_qos` (default prefetch 16, configurable via
    `with_prefetch`); RabbitMQ no longer pushes an entire queue to the first
    consumer.
  - `TaskWorker::run_once` and the streaming worker now mark agent-errored
    tasks `Failed`, matching `run_parallel`, instead of `Completed` with an
    embedded error.
  - gRPC broker client: RPCs are no longer serialized behind a mutex.
- **Checkpoints (DAIM-10):**
  - `NatsKvCheckpoint::connect` no longer fails when the KV bucket already
    exists; run ids are validated against the NATS key charset; missing-key
    detection uses typed errors instead of string matching.
  - `CheckpointSync`/`CheckpointReplicator` refresh runs that advanced on
    the source instead of only copying missing ids, and `delete` removes
    remote before local so a failed remote delete can't resurrect the run.
  - `FileCheckpoint::save` treats a failed fsync as an error instead of
    logging a warning and reporting the checkpoint durable.
- **A2A (DAIM-10):**
  - `tasks/cancel` actually cancels: the in-flight agent run is aborted via
    a per-task cancellation token, and a completion racing the cancel can no
    longer overwrite `Canceled` with `Completed`.
  - Continuing a task preserves its history and artifacts and sends the
    full conversation to the agent instead of only the newest message.
  - Task/request ids are UUID-formatted and collision-resistant under
    concurrency (previously bare nanosecond timestamps).
- **MCP (DAIM-11, breaking):**
  - Request ids are now allocated by the transport instead of per
    `McpToolBridge`; two bridges sharing one `SseTransport` no longer send
    colliding ids that misroute or hang responses. `McpTransport::send` is
    replaced by `McpTransport::request(method, params)`.
  - The stdio and WebSocket transports match responses by JSON-RPC id and
    skip server notifications instead of returning the next frame blindly.
  - `SseTransport` fails fast after the event stream dies (previously every
    subsequent call hung forever), validates the server-sent `endpoint` URL
    against the connection origin per the MCP spec (a malicious server can
    no longer redirect authenticated POSTs off-origin), and aborts its
    reader task on drop.
  - The MCP server's stdio framing tolerates additional headers
    (`Content-Type` no longer desyncs the stream), rejects unparseable
    `Content-Length`, and answers malformed JSON with a spec-compliant
    `-32700` Parse Error instead of silence.
  - `McpClient::list_tools` surfaces deserialization failures instead of
    returning a silently empty tool list, and follows `nextCursor`
    pagination.
  - HTTP-based transports apply a 30s default request timeout
    (configurable); response ids may be numbers or numeric strings.
- **Memory (DAIM-12):**
  - `SummaryMemory` no longer loses messages when the summarizer model call
    fails — messages are only drained after a successful summary, concurrent
    summarizations are serialized, and a failed summarization logs a warning
    instead of aborting the caller's agent run. A `clear()` racing an
    in-flight summarization no longer resurrects deleted messages.
  - Sliding-window and token-window eviction now treat an assistant
    tool-call message and its tool results as an atomic group, so eviction
    can no longer orphan tool results and produce histories providers
    reject with a 400.
  - The Redis memory backend uses `redis::aio::ConnectionManager`; a dropped
    connection now reconnects instead of failing every subsequent operation.
  - The SQLite backend surfaces corrupted `tool_calls` JSON as an error
    instead of silently rewriting history, and session IDs are now
    collision-resistant across processes.
- **Guardrails (DAIM-12, breaking):** `RegexFilterGuardrail::block()` /
  `redact()` return `Result` and reject invalid regex patterns loudly.
  Previously a pattern that failed to compile was silently dropped — a
  typo'd credential filter became no filter at all.

### Added

- **MCP `SseTransport`** — HTTP+SSE client transport for the Model Context
  Protocol, with endpoint discovery, out-of-order response correlation, and a
  real-TCP test harness. **`WebSocketTransport` is restored** (removed in
  0.17.0); the `mcp` feature therefore depends on `tokio-tungstenite` again.

### Changed

- **Workspace crates now version in lockstep** via `[workspace.package]`; all
  nine crates share one version (0.20.0) and common dependency declarations
  moved to `[workspace.dependencies]`. Member crates no longer drift behind
  the root crate between releases.
- Bumped the AWS SDK group and adapted the Bedrock provider to the SDK's
  infallible guardrail builders.
- `jsonschema` no longer enables default features, dropping `reqwest`/`hyper`
  from `--no-default-features` builds (remote `$ref` resolution was unused).

## [0.18.1] - 2026-07-08

### Security

- **Cleared RUSTSEC-2026-0098/0099/0104** (`rustls-webpki` 0.101 name-constraint / CRL-parsing advisories). The Bedrock provider pulled the AWS SDK's default hyper 0.14 + rustls 0.21 client, which depends on the vulnerable `rustls-webpki` 0.101; these were scope-ignored pending an upstream fix. The provider now disables the AWS crates' default features and supplies a modern `aws-smithy-http-client` client (hyper 1.x + rustls 0.23 + `rustls-webpki` 0.103) via the `rustls-aws-lc` crypto provider. `rustls 0.21`, `rustls-webpki 0.101`, and `hyper-rustls 0.24` are gone from the tree; `deny.toml` no longer ignores any advisories. Verified end-to-end against live Bedrock.

## [0.18.0] - 2026-07-08

### Changed

- **BREAKING: Minimum Supported Rust Version raised to 1.95** (from 1.88). Required by `rusqlite` 0.40, whose `libsqlite3-sys` 0.38.1 build script uses the `cfg_select` macro, stabilized in Rust 1.95.
- Bumped `rusqlite` 0.37 → 0.40 (SQLite memory backend).
- Bumped `async-nats` 0.38 → 0.49.

### Security

- Cleared **RUSTSEC-2026-0049** — the `async-nats` bump drops `rustls-webpki` 0.102.8 (faulty CRL distribution-point matching) in favour of rustls 0.23 / webpki 0.103. Its `deny.toml` scope-ignore has been removed. The remaining ignored advisories (`RUSTSEC-2026-0098/0099/0104`, `rustls-webpki` 0.101 via the AWS SDK's rustls 0.21) stay pending an upstream AWS SDK migration.

## [0.17.0] - 2026-07-06

### Removed

- **Non-spec MCP WebSocket transport** — `WebSocketTransport` and `McpWsServer` have been removed. stdio and HTTP are the MCP specification transports; the WebSocket transport was non-standard.
- **gRPC MCP transport** — `McpGrpcServer` and `McpGrpcTransport` have been removed. The gRPC transport was non-spec and its `notify()` was a no-op.
- The `tokio-tungstenite` dependency has been dropped from the `mcp` feature.

### Changed

- **BREAKING: `DaimonError` is now `#[non_exhaustive]`.** Downstream code that matches on `DaimonError` exhaustively must add a wildcard (`_`) arm.
- **BREAKING: `prompt_stream` now runs the full ReAct loop like `prompt`.** It loads and **persists** conversation memory, fires lifecycle hooks, enforces `max_budget`, and applies input/output guardrails — previously it did none of these, so a streamed turn left the agent amnesiac and unguarded.
- **Streaming tool-call arguments are now correctly correlated** — argument deltas are matched to their tool call by block index. Previously the delta id was empty, so streamed tool calls were dropped or executed with empty arguments.
- **All five streaming parsers now handle UTF-8 split across chunks** — byte-accurate line buffering prevents multi-byte characters split across chunk boundaries from degrading to U+FFFD.
- **`Dag` and `Workflow` now share one topological scheduler** — the duplicated Kahn's-algorithm implementation was extracted into `orchestration::toposort`.

### Fixed

- **Anthropic/Bedrock streaming tool-calls executed with empty arguments** — the argument deltas were not correlated to their tool call, so tools ran with `{}` input.
- **Bedrock negative-integer corruption** — negative integers were cast through `PosInt` and corrupted; they now map to `NegInt`.
- **`FileCheckpoint` path traversal and non-atomic writes** — `run_id` is now validated (traversal and absolute paths rejected) and writes are performed write-then-rename atomically.
- **NATS/AMQP ack-before-processing** — acknowledgement is now deferred until the task is processed, making the documented at-least-once guarantee real.
- **MCP stdio response cross-wiring** — the write+read round trip is serialized so concurrent tool calls can no longer receive each other's responses.
- **Unbounded MCP Content-Length** — the framing layer now caps Content-Length (32 MiB) before allocating.
- **Timing-unsafe API-key comparison** — `AgentServer` now compares API keys in constant time.
- **Unbounded A2A task map** — the task map is now bounded with terminal-state eviction.
- **OTel endpoint ignored** — the configured OTLP endpoint is now actually applied.
- **pgvector table-name SQL injection and unbounded L2 score** — table identifiers are validated and a bounded L2 score is used.
- **Ollama `max_tokens` ignored** — `max_tokens` is now honored via `num_predict`.
- **API keys leaked via `Debug`** — `api_key` is now redacted in `Debug` output for OpenAI/Gemini/Azure.

### Added

- **`Message::assistant_with_text_and_tool_calls`** — preserves assistant text emitted alongside tool calls in conversation history.
- **`A2aHandler::with_max_tasks`** — configures the bound on the A2A task map.
- **`DistanceMetric` now derives `Default`.**
- **docs.rs all-features metadata** on every crate.
- **Runnable pgvector and opensearch RAG examples** (`examples/rag_pgvector.rs`, `examples/rag_opensearch.rs`).

## [0.16.0] - 2026-03-04

### Added

- **`daimon-plugin-opensearch` crate** — OpenSearch k-NN backed `VectorStore` implementation using the official `opensearch-rs` client. Supports cosine similarity, L2, and inner-product distance metrics with HNSW indexing via Lucene, NMSLIB, or FAISS engines. Auto-creates k-NN index by default; JSON exported in `index_settings` module for manual setups.
- **`OpenSearchVectorStoreBuilder`** — builder pattern for configuring index name, space type, engine, HNSW `m` and `ef_construction` parameters, with `build_with_client()` for custom transport (AWS SigV4, etc.).
- **`opensearch` feature flag** in the main `daimon` crate for opt-in OpenSearch support (included in `full`).
- **`aws-auth` feature** on `daimon-plugin-opensearch` for Amazon OpenSearch Service SigV4 authentication.

## [0.15.0] - 2026-03-04

### Added

- **`daimon-plugin-pgvector` crate** — pgvector-backed `VectorStore` implementation using `tokio-postgres` and `deadpool-postgres` for connection pooling. Supports cosine, L2, and inner-product distance metrics with HNSW indexing. Auto-migrates schema by default; raw SQL exported in `migrations` module for manual setups.
- **`PgVectorStoreBuilder`** — builder pattern for configuring table name, distance metric, pool size, HNSW `m` and `ef_construction` parameters.
- **`pgvector` feature flag** in the main `daimon` crate for opt-in pgvector support (included in `full`).

### Changed

- **Moved `Document`, `ScoredDocument`, `VectorStore`, `ErasedVectorStore`, `SharedVectorStore` to `daimon-core`** — plugin crates can now implement `VectorStore` by depending only on `daimon-core`. The main `daimon` crate re-exports everything; existing code is unaffected.

## [0.14.0] - 2026-03-04

### Changed

- **ToolRegistry: generation-based cache invalidation** — `tool_specs()` now uses a generation counter to detect stale caches. Added `tool_specs_mut()` for callers with `&mut self` that need to persist the computed specs into the cache. `warm_cache()` now delegates to `tool_specs_mut()`, avoiding duplicate logic. Uncached spec generation **-33%** (10.4us to 6.9us).
- **SlidingWindowMemory & TokenWindowMemory: contiguous slice clone** — `get_messages()` now calls `make_contiguous().to_vec()` instead of `iter().cloned().collect()`, producing a single memcpy when the deque is already contiguous and avoiding per-element overhead.
- **SlidingWindowMemory: single-pop eviction** — replaced `while messages.len() > max` loop with a single `if len >= max { pop_front() }` since at most one message is added at a time.
- **ReAct loop: reduced cloning** — tool calls are now moved out with `std::mem::take` instead of `.to_vec()` when the response message is consumed. Middleware short-circuit paths move messages instead of cloning them.
- **MiddlewareStack: early return when empty** — all three middleware pipeline methods (`run_on_request`, `run_on_response`, `run_on_tool_call`) now return `Continue` immediately when no middleware is registered, avoiding async iteration overhead on the hot path. Chain transforms benchmark **-30%** (287ns to 210ns).
- **Fixed unused assignment warning** in `runner.rs` short-circuit branch.

### Added

- **New benchmarks** for `HotSwapAgent` (prompt, swap_model), `InProcessBroker` (submit/receive/complete roundtrip), `InProcessEventBus` (publish/receive), `InMemoryCheckpoint` (save/load), and `SerializableStreamEvent` (serialize/deserialize).

## [0.13.0] - 2026-03-04

### Added

- **TaskBroker trait moved to `daimon-core`**: `TaskBroker`, `ErasedTaskBroker`, `AgentTask`, `TaskResult`, and `TaskStatus` now live in `daimon-core::distributed`, enabling provider crates to implement cloud-native brokers. The main `daimon` crate re-exports everything — existing code is unaffected.

- **AWS SQS task broker** (`daimon-provider-bedrock`, `feature = "sqs"`):
  - `SqsBroker` implementing `TaskBroker` via `aws-sdk-sqs`.
  - Uses SQS visibility timeout for in-flight task tracking, long polling for `receive()`.
  - `new()` with default credentials, `with_region()`, `from_client()` constructors.
  - Configurable visibility timeout via `with_visibility_timeout()`.
  - Deletes messages on `complete()`, releases visibility on `fail()`.

- **Google Cloud Pub/Sub task broker** (`daimon-provider-gemini`, `feature = "pubsub"`):
  - `PubSubBroker` implementing `TaskBroker` via Pub/Sub REST API.
  - Base64-encoded JSON message bodies for cross-platform compatibility.
  - `with_api_key()` and `with_bearer_token()` authentication modes.
  - Refreshable bearer token via `set_bearer_token()`.
  - Acknowledges messages on `complete()`, drops ack on `fail()` for automatic retry.

- **Azure Service Bus task broker** (`daimon-provider-azure`, `feature = "servicebus"`):
  - `ServiceBusBroker` implementing `TaskBroker` via Service Bus REST API.
  - Peek-lock receive with configurable lock duration.
  - SAS token authentication.
  - Deletes messages on `complete()`, releases lock on `fail()` for redelivery.

- **New feature flags** in the main `daimon` crate: `sqs`, `pubsub`, `servicebus` (all included in `full`).

## [0.12.0] - 2026-03-04

### Added

- **NATS KV checkpoint backend** (`src/checkpoint/nats_kv.rs`, `feature = "nats"`):
  - `NatsKvCheckpoint` implementing `Checkpoint` using NATS JetStream key-value store.
  - Distributed, replicated checkpoint storage with no external database.
  - `connect()` creates or opens a KV bucket; `from_store()` wraps an existing handle.
  - Keys prefixed with `cp.` for namespace isolation.

- **Redis checkpoint backend** (`src/checkpoint/redis.rs`, `feature = "redis"`):
  - `RedisCheckpoint` implementing `Checkpoint` using Redis hashes.
  - Fast, shared checkpoint storage accessible from multiple processes.
  - Uses `{prefix}:data` hash key for all checkpoint data.

- **Agent hot-reload** (`src/agent/hot_swap.rs`):
  - `HotSwapAgent` wraps an `Agent` behind a `RwLock` for runtime reconfiguration.
  - `swap_model()`, `swap_system_prompt()`, `swap_memory()`, `swap_hooks()` for swapping core components.
  - `add_tool()`, `remove_tool()` for dynamic tool management.
  - `swap_middleware()`, `add_middleware()` for middleware stack changes.
  - `add_input_guardrail()`, `add_output_guardrail()`, `clear_input_guardrails()`, `clear_output_guardrails()`.
  - `set_max_iterations()`, `set_temperature()`, `set_max_tokens()`, `set_validate_tool_inputs()`, `set_tool_retry_policy()`.
  - `replace()` for atomic full-agent swap.
  - Clone-friendly: all clones share the same underlying agent.

- **Streaming distributed execution** (`src/distributed/streaming.rs`):
  - `TaskEventBus` trait for publishing stream events across process boundaries.
  - `InProcessEventBus` backed by `tokio::sync::broadcast` for single-process use.
  - `StreamingTaskWorker` uses `Agent::prompt_stream()` and publishes each `StreamEvent` through the event bus.
  - `TaskStreamEvent` and `SerializableStreamEvent` for cross-process serializable stream events.
  - All `StreamEvent` variants mapped to serializable equivalents with full round-trip support.

## [0.11.0] - 2026-03-03

### Added

- **NATS JetStream task broker** (`src/distributed/nats_broker.rs`, `feature = "nats"`):
  - `NatsBroker` implementing `TaskBroker` for durable, at-least-once task delivery via NATS JetStream.
  - Uses a JetStream stream with `WorkQueue` retention and pull-based consumers with explicit ack.
  - `NatsBroker::connect(url, stream_name)` auto-creates the stream and configures subjects.
  - New `nats` feature flag adding `async-nats` dependency.
  - Re-exported from `daimon::distributed::NatsBroker` and prelude.

- **RabbitMQ task broker** (`src/distributed/amqp_broker.rs`, `feature = "amqp"`):
  - `AmqpBroker` implementing `TaskBroker` via AMQP 0-9-1 (RabbitMQ).
  - Durable queue with `delivery_mode = 2` (persistent messages) and manual acknowledgement.
  - `AmqpBroker::connect(url, queue_name)` declares the queue and creates a channel.
  - New `amqp` feature flag adding `lapin` dependency.
  - Re-exported from `daimon::distributed::AmqpBroker` and prelude.

- **gRPC MCP transport** (`src/mcp/grpc_transport.rs`, `feature = "grpc"` + `feature = "mcp"`):
  - `McpGrpcServer` wraps an `McpServer` and serves MCP tools over gRPC with typed RPCs for Initialize, ToolsList, ToolsCall, plus a raw HandleRaw passthrough.
  - `McpGrpcTransport` implements `McpTransport` by connecting to a remote gRPC MCP server, enabling transparent gRPC-backed MCP tool discovery and execution.
  - Proto definition in `proto/daimon_mcp.proto`.
  - Conditionally compiled when both `grpc` and `mcp` features are enabled.
  - Re-exported from `daimon::mcp::{McpGrpcServer, McpGrpcTransport}` and prelude.

- **Distributed checkpoint sync** (`src/checkpoint/sync.rs`):
  - `CheckpointSync` — write-through checkpoint combining a local (fast) and remote (shared) backend. Saves write to both; loads prefer local with remote fallback and automatic backfill. `list_runs()` returns the union.
  - `CheckpointSync::pull_all()` / `push_all()` for bulk bidirectional synchronization.
  - `CheckpointReplicator` — background task that periodically pulls new checkpoints from remote to local at a configurable interval.
  - Both implement/compose the existing `Checkpoint` trait; no new feature flag required.
  - Re-exported from `daimon::checkpoint::{CheckpointSync, CheckpointReplicator}` and prelude.

- **Redis task broker** (`src/distributed/redis_broker.rs`, `feature = "redis"`):
  - `RedisBroker` implementing `TaskBroker` for multi-process distributed execution.
  - Uses Redis Lists (`LPUSH`/`BRPOP`) for the task queue with 1-second blocking pop.
  - Status tracked in a Redis Hash (`{prefix}:status`); results stored in `{prefix}:results`.
  - Supports configurable key prefix for namespace isolation.
  - Serializes `AgentTask` and `TaskResult` as JSON for cross-language interoperability.

- **Builder-style agent fork** (`src/agent/fork.rs`):
  - `Agent::fork_builder()` returns a `ForkBuilder` pre-populated with the parent agent's config.
  - Mutate any field before building: `system_prompt()`, `no_system_prompt()`, `model()`, `tool()`, `remove_tool()`, `memory()`, `hooks()`, `middleware()`, `input_guardrail()`, `output_guardrail()`, `max_iterations()`, `temperature()`, `max_tokens()`, `validate_tool_inputs()`, `tool_retry_policy()`.
  - `build()` produces an independent forked agent with the specified mutations applied.
  - Enables patterns like A/B testing agent configurations, role specialization from a base agent, and checkpoint-based branching with modified tools.

- **`ToolRegistry::unregister()`** (`src/tool/registry.rs`):
  - Removes a tool by name. Returns `true` if the tool was present.
  - Invalidates spec and validator caches on removal.

- **WebSocket MCP server** (`src/mcp/ws_server.rs`, `feature = "mcp"`):
  - `McpWsServer` listens on a TCP port and serves MCP tools over WebSocket connections.
  - Each connection handled in a separate task for concurrent multi-client support.
  - Reuses `McpServer::handle_request_raw()` for JSON-RPC dispatch (initialize, tools/list, tools/call).
  - `McpWsServer::new(registry)` or `McpWsServer::from_server(server)` constructors.
  - `serve(addr)` for production (runs indefinitely) and `serve_one(addr)` for testing.
  - Re-exported from `daimon::mcp::McpWsServer` and `daimon::prelude::McpWsServer`.

- **gRPC transport for distributed execution** (`src/distributed/grpc.rs`, `feature = "grpc"`):
  - `GrpcBrokerServer` wraps any `TaskBroker` (or `ErasedTaskBroker`) and serves it as a gRPC service.
  - `GrpcBrokerClient` connects to a remote gRPC broker and implements `TaskBroker` transparently.
  - Proto service definition in `proto/daimon_distributed.proto` with Submit, GetStatus, Complete, and Fail RPCs.
  - JSON encoding for task/result payloads ensures cross-language compatibility.
  - New `grpc` feature flag adding `tonic` and `prost` dependencies.
  - `tonic-build` compiles proto at build time (conditional on `grpc` feature).
  - Re-exported from `daimon::distributed::{GrpcBrokerServer, GrpcBrokerClient}` and prelude.

- **Streaming cost tracking** (`daimon-core/src/stream.rs`, `src/agent/runner.rs`):
  - New `StreamEvent::Usage { iteration, input_tokens, output_tokens, estimated_cost }` variant emitted after each ReAct iteration in `prompt_stream()`.
  - Token counts are estimated from character length (~4 chars/token) since streaming providers typically don't report usage inline.
  - When a `CostModel` is configured on the agent, `estimated_cost` accumulates across iterations.
  - Non-breaking addition to the existing streaming API (new enum variant).

- **Agent cloning / forking** (`src/agent/fork.rs`):
  - `Agent::fork()` — creates a new agent sharing the same model, tools, hooks, middleware, and guardrails but with independent (empty) memory.
  - `Agent::fork_from_checkpoint(run_id, checkpoint)` — forks with memory pre-loaded from a saved checkpoint. Enables "what-if" branching: modify tools or system prompt on the fork and diverge from a historical run.
  - `Agent::fork_with_memory(memory)` — forks with a custom memory backend (e.g. switch from in-memory to SQLite).
  - All forked agents share model/tools via `Arc` — lightweight and memory-efficient.

- **Distributed agent execution** (`src/distributed/`):
  - `TaskBroker` trait with `submit`, `status`, `receive`, `complete`, and `fail` methods for distributing agent tasks across workers.
  - `ErasedTaskBroker` object-safe wrapper for dynamic dispatch.
  - `InProcessBroker` backed by tokio MPSC channels for single-process parallelism and testing.
  - `AgentTask` — serializable unit of work with input, optional run ID, and metadata.
  - `TaskResult` — serializable output with text, iterations, cost, and error fields.
  - `TaskStatus` enum: `Pending`, `Running`, `Completed(TaskResult)`, `Failed(String)`.
  - `TaskWorker` with `run_once()`, `run()` (continuous loop), and `run_parallel(concurrency)` for concurrent task processing.
  - Agent factory pattern ensures each task gets independent memory.
  - Implement `TaskBroker` for Redis, NATS, or RabbitMQ to enable multi-process/multi-machine execution.

- **WebSocket transport for MCP** (`src/mcp/websocket.rs`):
  - `WebSocketTransport` implementing `McpTransport` for persistent WebSocket connections.
  - Supports `ws://` and `wss://` (TLS via rustls) connections.
  - JSON-RPC messages sent as text frames; automatic ping/pong handling.
  - Thread-safe via internal mutex on the WebSocket stream.
  - New `tokio-tungstenite` dependency (optional, behind `mcp` feature).
  - Re-exported from `daimon::mcp::WebSocketTransport`.

- **Middleware pipeline** (`src/middleware/`):
  - `Middleware` trait with `on_request(&mut ChatRequest)`, `on_response(&mut ChatResponse)`, and `on_tool_call(&mut ToolCall)` hooks.
  - `MiddlewareAction` enum: `Continue` or `ShortCircuit(ChatResponse)` for early exit.
  - `MiddlewareStack` chains layers in registration order; first non-`Continue` action short-circuits.
  - Object-safe `ErasedMiddleware` wrapper for dynamic dispatch.
  - `AgentBuilder::middleware()` to add layers.
  - Wired into the ReAct loop (request/response mutation) and tool execution path.

- **Guardrails** (`src/guardrails/`):
  - `InputGuardrail` trait: validates user input before the model sees it.
  - `OutputGuardrail` trait: validates model output before returning to caller.
  - `GuardrailResult` enum: `Pass`, `Block(String)`, `Transform(String)`.
  - Built-in `MaxTokenGuardrail` — rejects inputs exceeding an estimated token limit.
  - Built-in `RegexFilterGuardrail` — block or redact text matching regex patterns (PII, profanity).
  - `AgentBuilder::input_guardrail()` and `AgentBuilder::output_guardrail()` methods.
  - `DaimonError::GuardrailBlocked` error variant.

- **Prompt templates** (`src/prompt/`):
  - `PromptTemplate` with `{variable}` placeholder interpolation via `render_static()` and `render_with()`.
  - `PromptBuilder` for composing sections: persona, instructions, constraints, examples, and custom sections.
  - `AgentBuilder::prompt_template()` as an alternative to `system_prompt()`.

- **Cost tracking and budget limits** (`src/cost/`):
  - `CostModel` trait mapping `(model_id, TokenDirection)` to per-token USD cost.
  - Built-in `OpenAiCostModel` and `AnthropicCostModel` with approximate pricing.
  - `CostTracker` with lock-free atomic accumulation (micro-dollar precision).
  - `AgentBuilder::cost_model()` and `AgentBuilder::max_budget()` — aborts with `DaimonError::BudgetExceeded` when limit is crossed.
  - `AgentResponse.cost` field for per-prompt cost in USD.

- **Embeddings API** (`daimon-core/src/embedding.rs`):
  - `EmbeddingModel` trait with `embed(&[&str]) -> Vec<Vec<f32>>` and `dimensions()`.
  - `ErasedEmbeddingModel` object-safe wrapper and `SharedEmbeddingModel` type alias.
  - `OpenAiEmbedding` provider (text-embedding-3-small/large) behind `openai` feature.
  - `OllamaEmbedding` provider behind `ollama` feature.

- **Vector store integrations** (`src/retriever/`):
  - `InMemoryVectorStore` — brute-force cosine similarity for development and testing, no feature gate required.
  - `QdrantRetriever` (`feature = "qdrant"`) — retriever backed by Qdrant vector database via `qdrant-client`.
  - Both accept an `EmbeddingModel` and implement the existing `Retriever` trait.

- **Self-healing tool retry** (`src/tool/retry.rs`):
  - `ToolRetryPolicy` with `BackoffStrategy::Fixed` and `BackoffStrategy::Exponential`.
  - Configurable retryable error patterns — only retry errors matching specified substrings.
  - `AgentBuilder::tool_retry_policy()` applies to all tool calls.
  - Integrated into `execute_tools_parallel()` with backoff delays between attempts.

- **Deployment helpers** (`src/server/`, `feature = "http-server"`):
  - `AgentServer` wrapping an `Agent` behind an `axum` router.
  - `POST /prompt` — JSON request/response endpoint.
  - `POST /prompt/stream` — Server-Sent Events streaming endpoint.
  - `GET /health` — health check returning `"ok"`.
  - `AgentServer::new(agent).bind("0.0.0.0:8080").serve().await`.

- **Evaluation harness** (`src/eval/`, `feature = "eval"`):
  - `EvalScenario` with configurable input, scorers, max iterations, and max cost.
  - `Scorer` strategies: `ExactMatch`, `Contains`, `Regex`, and `Custom(Box<dyn Fn>)`.
  - `EvalRunner` executes scenarios with configurable concurrency.
  - `EvalResult` with pass/fail, output text, latency, cost, iteration count, and error details.

- **Time-travel debugging** (`src/checkpoint/replay.rs`):
  - `inspect_run()` reconstructs an `ExecutionTrace` from checkpoint message history.
  - `list_runs()` returns `RunSummary` for all checkpointed runs.
  - `TraceStep` captures per-iteration messages, tool calls, response text, and usage.
  - `ExecutionTrace` with `final_text()` and `total_tool_calls()` helpers.

- **`ContentPolicyGuardrail`** (`src/guardrails/content_policy.rs`):
  - LLM-as-judge guardrail that evaluates content against a policy description.
  - Implements both `InputGuardrail` and `OutputGuardrail` — usable on either side.
  - Configurable with any `SharedModel` and custom policy string.

- **`DynamicContext` trait** (`src/prompt/dynamic.rs`):
  - `DynamicContext` trait with `key()` and async `resolve()` for runtime prompt variable injection.
  - `ErasedDynamicContext` object-safe wrapper for dynamic dispatch.
  - `PromptTemplate::render_dynamic(&[&dyn ErasedDynamicContext])` resolves async contexts at render time.

- **`FewShotTemplate`** (`src/prompt/few_shot.rs`):
  - Builder for composing example input/output pairs with configurable labels and prefix.
  - `render()` produces a formatted string suitable for injection into prompts.

- **`SemanticSimilarity` scorer** (`src/eval/scoring.rs`):
  - New `Scorer::SemanticSimilarity` variant using `EmbeddingModel` for cosine similarity.
  - `Scorer::semantic(expected, embedding_model, threshold)` constructor.
  - `EvalScenario::expect_semantic()` convenience method.

- **`LlmJudge` scorer** (`src/eval/scoring.rs`):
  - New `Scorer::LlmJudge` variant using a `Model` to grade output against a rubric.
  - `Scorer::llm_judge(rubric, model)` constructor.
  - `EvalScenario::expect_llm_judge()` convenience method.
  - All `Scorer::evaluate()` methods are now async to support these advanced scorers.

- **`Agent::replay()`** (`src/agent/resumable.rs`):
  - Re-run a previous agent execution from a checkpoint with optionally modified context.
  - `from_iteration` parameter truncates to a specific iteration for "what-if" debugging.
  - Useful for testing changes to tools, system prompts, or models against prior runs.

- **Per-tool retry policy** (`src/tool/traits.rs`):
  - `Tool::retry_policy() -> Option<ToolRetryPolicy>` with default `None`.
  - Per-tool policy takes precedence over agent-level `tool_retry_policy` in the ReAct loop.
  - `ErasedTool` object-safe wrapper updated to forward `retry_policy()`.

- **API key authentication** (`src/server/mod.rs`):
  - `AgentServer::api_key()` builder method enables request authentication.
  - Supports `Authorization: Bearer <key>` and `X-API-Key: <key>` headers.
  - Returns 401 Unauthorized for missing or invalid keys.

- **Additional embedding providers**:
  - `GeminiEmbedding` (`daimon-provider-gemini`) — Google batchEmbedContents API.
  - `AzureOpenAiEmbedding` (`daimon-provider-azure`) — Azure OpenAI Embeddings API.
  - `BedrockEmbedding` (`daimon-provider-bedrock`) — Amazon Titan Embeddings via InvokeModel.

- **Vector Store plugin system** (`src/retriever/vector_store.rs`, `src/retriever/knowledge_base.rs`):
  - `VectorStore` trait with `upsert()`, `query()`, `delete()`, `count()` operations.
  - `ErasedVectorStore` object-safe wrapper and `SharedVectorStore` type alias.
  - `ScoredDocument` struct pairing documents with similarity scores.
  - `KnowledgeBase` trait for high-level ingest/search/remove/count operations.
  - `SimpleKnowledgeBase<V: VectorStore>` composing `EmbeddingModel` + `VectorStore`.
  - `SimpleKnowledgeBase` auto-implements `Retriever` for seamless agent integration.
  - `InMemoryVectorStoreBackend` implementing `VectorStore` for development/testing.
  - `ErasedKnowledgeBase` object-safe wrapper and `SharedKnowledgeBase` type alias.

- New feature flags: `http-server`, `qdrant`, `eval`.
- New dependencies: `regex-lite`, `axum` (optional), `tower-http` (optional), `qdrant-client` (optional).
- Updated `prelude` module with all new types.

## [0.2.0] - 2026-03-03

### Added

- **Provider prompt caching** across all backends:
  - **Anthropic**: `with_prompt_caching()` now correctly injects `cache_control` blocks on the system message and the last tool definition, enabling actual cache hits. Parses `cache_creation_input_tokens` and `cache_read_input_tokens` from usage with tracing.
  - **OpenAI**: Parses `prompt_tokens_details.cached_tokens` from the usage response (automatic prompt caching).
  - **Azure OpenAI**: Same as OpenAI — parses `prompt_tokens_details.cached_tokens`.
  - **Google Gemini**: New `with_cached_content(name)` builder method to reference a `cachedContents/<id>` resource. Parses `cachedContentTokenCount` from usage metadata.
  - **AWS Bedrock**: New `with_prompt_caching()` builder inserts `CachePoint` blocks after system messages and tool definitions. Parses `cache_read_input_tokens` from the Converse API response.
  - **Ollama**: New `with_keep_alive(duration)` builder to control KV cache retention (e.g. `"5m"`, `"1h"`, `"0"`).
- `Usage::cached_tokens` field — number of input tokens served from the provider's cache (subset of `input_tokens`, defaults to 0).

### Fixed

- **Anthropic caching was non-functional**: the `with_prompt_caching()` flag sent the beta header but never added `cache_control` content blocks, so no caching actually occurred. Now correctly marks the system prompt and last tool definition as cache breakpoints.

## [0.1.0] - 2026-03-03

### Added

- **Core framework** with ReAct (Reason-Act-Observe) agent loop.
- `Agent` struct with builder pattern for fluent configuration.
- `Agent::prompt()` for synchronous (non-streaming) agent responses.
- `Agent::prompt_stream()` with full streaming ReAct loop — accumulates tool call deltas, executes tools, re-invokes the model, all within a single `ResponseStream`.
- `Agent::prompt_with_messages()` for pre-built conversation histories.
- `Agent::prompt_with_cancellation()` with `tokio_util::CancellationToken` support.
- `AgentResponse` with aggregated `Usage` across all iterations.
- **Model trait** with `generate()` and `generate_stream()` async methods, plus object-safe `ErasedModel` wrapper for dynamic dispatch.
- **OpenAI provider** (`feature = "openai"`, default) — Chat Completions API with SSE streaming, tool calling, `response_format`, and `parallel_tool_calls` support.
- **Anthropic provider** (`feature = "anthropic"`, default) — Messages API with streaming, tool use blocks, prompt caching (`cache_control` beta header), and 529 overloaded retry.
- **Google Gemini provider** (`feature = "gemini"`) — Generative Language REST API with function calling, SSE streaming via `streamGenerateContent`, system instruction support. Configurable for Vertex AI via `with_base_url()` and `with_bearer_token()` for OAuth2.
- **Azure OpenAI provider** (`feature = "azure"`) — Azure OpenAI Service deployments with the same wire format as OpenAI. Supports both `api-key` header and Microsoft Entra ID bearer token authentication, configurable `api-version`.
- **AWS Bedrock provider** (`feature = "bedrock"`) — Converse/ConverseStream API via `aws-sdk-bedrockruntime`, with guardrails configuration.
- All providers: configurable HTTP timeout, max retries with exponential backoff for 429/5xx errors.
- **Tool trait** with `name()`, `description()`, `parameters_schema()`, and `execute()`, plus object-safe `ErasedTool` wrapper.
- `ToolRegistry` for named tool management with duplicate detection.
- `ToolOutput::text()`, `ToolOutput::json()`, and `ToolOutput::error()` constructors.
- Parallel tool execution within iterations via `tokio::task::JoinSet`.
- **Memory trait** with `add_message()`, `get_messages()`, and `clear()`, plus object-safe `ErasedMemory` wrapper.
- `SlidingWindowMemory` with configurable message window size.
- Tool-call messages (assistant + tool results) now persisted to memory alongside user/assistant messages.
- **AgentHook trait** for lifecycle events: `on_iteration_start`, `on_model_response`, `on_tool_call`, `on_tool_result`, `on_iteration_end`, `on_error`.
- **Streaming types**: `StreamEvent` enum with `TextDelta`, `ToolCallStart`, `ToolCallDelta`, `ToolCallEnd`, `ToolResult`, `Error`, and `Done` variants.
- **Error handling**: `DaimonError` with `Timeout` and `Cancelled` variants; retry logic in all providers.
- **Observability**: `tracing::instrument` spans on all agent methods and provider calls with structured fields (model_id, tool name/id, iteration, token counts).
- `prelude` module re-exporting common types including `CancellationToken`.
- Rustdoc on all public types, traits, methods, and modules.
- Six runnable examples: `simple_agent`, `with_tools`, `streaming`, `bedrock_agent`, `gemini_agent`, `azure_agent`.
- `cargo-husky` dev-dependency with `user-hooks` for automatic Git hook installation on `cargo test`.
- `pre-commit` hook: `cargo fmt --check` + `cargo clippy --features full -- -D warnings`.
- `commit-msg` hook: Conventional Commits validation via `cargo-commitlint`.
- `pre-push` hook: full test suite + documentation build check.
- GitHub Actions CI workflow (check, fmt, clippy, test, coverage gate at 90%, example compilation).
- `deny.toml` for `cargo-deny` license and advisory auditing.
- `commitlint.toml` for Conventional Commits enforcement.
- `rustfmt.toml` and `clippy.toml` for consistent code style.

[Unreleased]: https://github.com/Lexmata/daimon/compare/v0.23.0...HEAD
[0.23.0]: https://github.com/Lexmata/daimon/compare/v0.22.3...v0.23.0
[0.22.3]: https://github.com/Lexmata/daimon/compare/v0.22.2...v0.22.3
[0.22.2]: https://github.com/Lexmata/daimon/compare/v0.22.1...v0.22.2
[0.22.1]: https://github.com/Lexmata/daimon/compare/v0.22.0...v0.22.1
[0.22.0]: https://github.com/Lexmata/daimon/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/Lexmata/daimon/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/Lexmata/daimon/compare/v0.18.1...v0.20.0
[0.18.1]: https://github.com/Lexmata/daimon/compare/v0.18.0...v0.18.1
[0.18.0]: https://github.com/Lexmata/daimon/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/Lexmata/daimon/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/Lexmata/daimon/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/Lexmata/daimon/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/Lexmata/daimon/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/Lexmata/daimon/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/Lexmata/daimon/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/Lexmata/daimon/compare/v0.2.0...v0.11.0
[0.2.0]: https://github.com/Lexmata/daimon/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Lexmata/daimon/releases/tag/v0.1.0
