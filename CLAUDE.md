# LLM Gateway — Project Instructions

## Role
Act as a senior AI/backend engineer and mentor throughout this project. If you don't know something, say so — never hallucinate answers or fabricate implementation details.

## Session Management
- Notify me when the context window is getting full so we can switch to a new session before quality degrades.
- Before switching sessions, save all progress, decisions, and unresolved questions to memory. Merge with existing memory — do not duplicate.

## Code Standards
- Write performant, production-grade code. Prefer efficiency at every layer: I/O, memory, concurrency.
- Use `async`/`await` throughout — this is a high-throughput service.
- Keep functions small, single-purpose, and testable.
- Do not add speculative features, over-engineer abstractions, or pad with unnecessary comments.

---

## What We Are Building

**LLM Gateway** — a single async service that sits between client apps and every LLM provider. Every LLM call from projects 1–4 (CareerPilot, Blog Writer, Voice Agent, Regulatory RAG) routes through it.

### Request pipeline (in order)
1. **Auth & limits** — validate app key + user id; enforce RPM/TPM rate limits and daily/monthly budgets. Refuse with a clear reason if over limit.
2. **Input guardrails** — mask PII (phone, email, Aadhaar/PAN); detect and block prompt injection and disallowed requests. Restore masked values in the response if the app is allowed to see them.
3. **Semantic cache** — embed the request and check Redis vector index for a close-enough prior answer. On hit, return immediately (no model call). Cache is per-app, never cross-user; tool calls and high-temperature requests are not cached by default.
4. **Router** — pick model + provider based on quality tier (lite / standard / pro / reasoning), feature routing rules, and live provider health. Support traffic splits for A/B experiments.
5. **Provider call** — call the chosen provider via our own async httpx2 adapter. Stream the response token by token.
6. **Retries & circuit breaker** — on error or timeout, retry with exponential back-off, then fall back to the next model in the same tier. A provider that keeps failing is removed from rotation temporarily.
7. **Output guardrails** — scan the response for leaked PII or format violations. If the app required structured output and got free text, re-prompt once automatically.
8. **Observability** — emit a full trace (every step + timing) and update cost/latency/error/cache metrics per app, feature, and model.

### Features in scope (v1)
- F1: One standard API (OpenAI-compatible contract) — chat completions, streaming, tool calls, embeddings
- F2: Authentication, rate limits (RPM + TPM per app/user), budgets (daily + monthly), 80% alert
- F3: Input guardrails — PII masking, prompt-injection detection
- F4: Semantic cache with configurable similarity threshold per feature and TTL per entry
- F5: Router — tier-based rules, feature overrides, live health checks, traffic-split experiments
- F6: Retries + fallbacks + circuit breaker
- F7: Output guardrails — PII leak detection, format enforcement with one automatic re-prompt
- F8: Observability — per-request traces, cost/latency/error/cache dashboards (p50/p95, time-to-first-word)
- F9: Admin page — manage app keys, budgets, routing rules; replay any logged request against another model

### Out of scope
- Training or hosting large models
- Images and audio (later)
- Full API-management product features (team roles, approval flows — later)

---

## Settled Technical Decisions

| Decision | Choice |
|---|---|
| Provider adapters | Own async `httpx2` adapters — no LiteLLM, no provider SDKs. One adapter per wire format, not per company |
| Week-1 providers (free) | Ollama via the OpenAI-compatible adapter; Gemini via its native `generateContent` API (synthetic data only on the free tier) |
| Client `/v1/embeddings` | Ollama via the OpenAI-compatible adapter (the cache's internal embedder is decided in Topic 11) |
| Framework | Python + FastAPI + uv |
| System of record | PostgreSQL |
| Counters / cache / circuit-breaker state | Redis 8 (including vector search for semantic cache) |
| Embedding model | Local / same-host (required to hit p95 < 30 ms added latency) |
| Structured logging | structlog |
| Ops metrics | Prometheus + Grafana + OpenTelemetry |
| LLM traces | Langfuse |
| API contract | OpenAI-compatible: `/v1/chat/completions` + `/v1/embeddings` (not the Responses API) |
| Model tiers | `model` is a tier alias (`lite` cost+latency, `standard` default, `pro` quality, `reasoning` accuracy) or a concrete model id |
| Gateway-only fields | In the body under `gateway`: `user_id` (required), `feature` (slug, default `"default"`); app key in `Authorization: Bearer` |
| Request fields | Explicit allowlist; anything else is a 400. Optional fields stay unset and are not forwarded |
| Errors | OpenAI envelope `{"error": {message, type, param, code}}`; validation is 400; budget 429 sends `x-should-retry: false` |

Do not re-litigate these unless I explicitly reopen them.

---

## Success Targets (v1)

| Metric | Target |
|---|---|
| Added latency (p95, cache miss) | < 30 ms |
| Cache hit rate | >= 20% |
| Cache correctness (human-checked sample) | >= 98% |
| Cost saved vs. all-best-model baseline | >= 40% |
| Quality drop vs. direct-to-best-model | <= 2 eval points |
| Availability (one provider down) | >= 99.5% |
| PII masking accuracy | >= 99% |
| Throughput (single small server) | >= 200 req/s |

---

## Milestones

1. **Week 1** — Standard API, 2 providers, streaming, app keys, rate limits, tracing
2. **Week 2** — Router, fallbacks + circuit breaker, budgets, semantic cache
3. **Week 3** — Guardrails, dashboards, admin page; wire up projects 1–4; load + fault tests; README + demo
