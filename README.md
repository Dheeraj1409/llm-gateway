# LLM Gateway

**Cut LLM cost by 53% at a 19.6% cache hit rate, adding 27 ms at p95.**
<sub>Measured on stand-in traffic for four apps replayed at 10× speed (~200 req/s) on one laptop,
with a stub upstream; see [Results](#results) for what that does and doesn't show.</sub>

One async service between every app and every LLM provider. Apps call one OpenAI-compatible
API with their own key; the gateway applies limits, budgets and guardrails, answers from cache
when it can, picks the model, survives provider outages, and records what everything cost.

## How a request flows

```mermaid
flowchart LR
    apps["Apps<br/>(OpenAI SDK + app key)"] --> lb["HAProxy<br/>health checks"]
    lb --> gw1["Gateway copy 1"]
    lb --> gw2["Gateway copy 2"]
    gw1 & gw2 --> pipeline

    subgraph pipeline["Every chat request"]
        direction TB
        auth["1 Auth: app key, user id"] --> guard_in["2 Input guardrails:<br/>mask PII, flag/block injection"]
        guard_in --> route["3 Route: tier, feature rules,<br/>experiments, circuit state"]
        route --> cache{"4 Cache lookup<br/>exact / semantic"}
        cache -- hit --> reply["Answer<br/>(masked values restored)"]
        cache -- miss --> budget["5 Budgets, then<br/>rate limits (RPM/TPM)"]
        budget --> call["6 Provider call, streamed:<br/>retries, fallback, circuit breaker"]
        call --> guard_out["7 Output guardrails:<br/>leaks, format (one re-prompt)"]
        guard_out --> reply
    end

    call --> providers["Ollama / Gemini<br/>(any OpenAI-compatible API)"]
    pipeline -.-> redis[("Redis: limits, budgets,<br/>cache + vectors, circuits")]
    pipeline -.-> pg[("Postgres: keys, rules,<br/>usage ledger, request log")]
    pipeline -.-> obs["Prometheus + Grafana,<br/>OpenTelemetry traces"]
```

A cache hit skips budgets and rate limits: it costs nothing and calls no model.

## Results

Load and fault tests run the real gateway (Postgres, Redis, guardrails, cache, budgets) against
stub providers that stream canned tokens with a realistic delay (first token at 250 ms, ~1 s
per answer), because no free provider serves 200 req/s. Method, commands and caveats:
[loadtest/README.md](loadtest/README.md).

| Metric | Target | Result | |
|---|---|---|---|
| Added latency, p95 on cache misses | < 30 ms | **26.6 ms** replaying four apps' traffic; 15.3 ms on all-miss load | met |
| Throughput on one server | ≥ 200 req/s | **200 req/s with 4 workers**, 100% success; 2 workers saturate | met |
| Cache hit rate | ≥ 20% | **19.6%** (regulatory-rag 51%, others 0–10%) on stand-in traffic | just under |
| Cache correctness | ≥ 98% | **99.74%** of 2,308 hits auto-checked against labelled question pairs; human check of 100 pending | met (auto) |
| Cost saved vs all on the best model | ≥ 40% | **52.9%** (routing 49.5%, cache the rest) | met |
| Availability with a provider killed mid-test | ≥ 99.5% | **99.59%** over 90 s at 200 req/s | met |
| PII masking | ≥ 99% | **67%** of messages on an independent labelled set (emails 97%, phones 49%) | not met |
| Quality kept vs direct to the best model | ≤ 2 points drop | needs the apps' own evals | not measured |

What the numbers mean:

- **Added latency** is the gateway's own time per request, from its logs. The provider's time
  isn't included. Seen from the client, the gateway adds a little more (+32 ms to the first
  token at p95): parsing and queueing before the app's clock starts.
- **Throughput is CPU-bound.** Relaying a stream costs Python CPU per chunk (httpx2 → httpcore
  → h11, then Starlette), about 10 ms per request. 4 workers carry 200 req/s on this laptop and
  2 don't. Scale is horizontal: more workers or copies behind the load balancer.
- **Availability**: every failure was a stream already sending tokens when its provider died.
  Nothing can save those, since the client already has half of one model's answer. Requests
  not yet streaming retried and fell back to the other provider, and the circuit breaker took
  the dead one out within milliseconds in every process. With a fixed number of such
  failures, the percentage depends on the window: the same outage scores 99.4% over 60 s.
- **Hit rate and cost saved** depend on the stand-in traffic's assumptions: how often
  questions repeat, and which tier each feature uses. The real numbers will come from the apps'
  recorded traffic.
- **The semantic cache doesn't meet the correctness bar on look-alike questions.** At any
  threshold, at most 88% of its matches between similar questions are true duplicates.
  Overall correctness is high because 98% of hits are the same text. Semantic matching is off
  by default (exact, per user), and a feature should enable it only where a wrong answer costs
  less than a model call.
- **PII**: phone numbers in other countries' formats (`0044 …`, trunk `0`) are missed. The
  detector targets Indian numbers and numbers written with a +. Widening it is a trade against
  masking order numbers and amounts.

## Run it

Needs Docker, [uv](https://docs.astral.sh/uv/) and, for real answers, [Ollama](https://ollama.com)
with `llama3.2` pulled.

    cp .env.example .env                          # dev values for the compose services
    DOCKER_API_VERSION=1.44 docker compose up -d --wait   # Postgres :5433, Redis :6379
    uv sync
    .venv/bin/alembic upgrade head
    .venv/bin/gateway-admin fetch-embedder        # the semantic cache's model, ~23 MB
    .venv/bin/gateway-admin create-app blog-writer
    .venv/bin/gateway-admin create-key blog-writer --name dev    # prints the key once
    .venv/bin/uvicorn llm_gateway.main:app --port 8000

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="gwk_...")
reply = client.chat.completions.create(
    model="standard",  # a tier (lite, standard, pro, reasoning) or a model id
    messages=[{"role": "user", "content": "Summarise our refund policy in one line."}],
    extra_body={"gateway": {"user_id": "u-42", "feature": "faq"}},
)
```

- **Limits, budgets, routing, cache and guardrail rules:** `gateway-admin --help`, or the
  admin page: `.venv/bin/uvicorn llm_gateway.admin.app:app --port 8001`, with a key from
  `gateway-admin create-admin-key`.
- **Dashboards and alerts:** `docker compose --profile monitoring up -d`, then
  http://127.0.0.1:3000 ([deploy/README.md](deploy/README.md)).
- **Demo:** [`loadtest/demo.sh`](loadtest/demo.sh) kills a provider under live traffic while
  the dashboards watch (2 minutes).

## Production setup

- **No single point of failure.** `docker compose --profile replicas up -d --build` runs two
  gateway copies behind HAProxy on :8080. Any copy serves any request: limits, budgets, cache
  and circuit state live in Redis, and keys and rules in Postgres. HAProxy checks each copy's
  `/health/live` every second, takes a dead copy out within ~2 s, and resends a request only
  when it couldn't connect. It checks liveness, not readiness: readiness fails when Postgres
  is down, and since all copies share Postgres, a blip would pull every copy at once. A POST that reached a copy is never sent twice.
- **When a store fails.** Redis down: the cache and rate limits fail open (requests go
  through), and budgets fail closed (503, because money can't be checked). Postgres down: known
  keys keep working from each copy's cache.
- **Provider keys live in the environment** (from the platform's secret store), not in
  Postgres. The spec asks for them "stored encrypted". A secret manager does that without the
  gateway keeping an encryption key next to the ciphertext. App keys are stored as SHA-256
  hashes and rotate without downtime (`gateway-admin --help`).
- **Logs keep masked prompts only.** An app can turn on a request log (1–30 days) of masked
  requests and redacted answers, for the admin page to show and replay.

## Not done yet

- **Gemini as the second real provider.** The adapter is written and tested, but its models
  join the catalog after a live smoke test, which needs an API key. Until then, cross-provider
  fallback is shown with the stub providers.
- **Langfuse.** Traces go out over OpenTelemetry (OTLP), which Langfuse accepts. The settings
  are in `.env.example`; it still needs an account. Prompt and answer text isn't exported
  to traces yet.
- **Quality kept, and the apps' real traffic.** Both come when the four apps call through
  the gateway.
- **The human check of 100 cache hits**: fill in the last column of the sheet `loadtest/cache_check.py` writes (`loadtest/out/hits.csv`, git-ignored).
- Known limits: per-chunk CPU sets the throughput per worker. httpx2 can stall a POST
  ~40 ms on some kernels (notes kept outside the repo; it didn't show against the stubs).

## Layout

| Path | What |
|---|---|
| `src/llm_gateway/` | The service: `api/`, `pipeline/` (the request steps), `providers/`, `routing/`, `limits/`, `cache/`, `guardrails/`, `observability/`, `admin/` (separate process), `cli.py` (`gateway-admin`) |
| `migrations/` | Alembic migrations |
| `tests/` | `pytest` (702 tests; the Postgres and Redis ones need `TEST_DATABASE_URL` / `TEST_REDIS_URL`) |
| `deploy/` | Prometheus, alerts, Grafana dashboards, HAProxy |
| `loadtest/` | Stub provider, load generator, replay traffic, fault test, cache and PII checks, demo |
