# Load and fault tests

The real gateway (Postgres keys, Redis limits, budgets, exact cache and circuits, default
guardrails, metrics) in front of two fake providers. Ollama can't serve 200 req/s on one
machine, and free cloud tiers are far below that, so the upstream is a stub that streams canned
tokens with a set latency.

| File | What |
|---|---|
| `stub.py` | Fake OpenAI-compatible provider: first token after `--ttft-ms`, then one every `--token-ms`; optional injected 500s and mid-stream cuts |
| `app.py` | The gateway with its catalog on stub-a (:9001) and stub-b (:9002); every tier has one model on each |
| `load.py` | Open-loop generator: sends on schedule whatever the responses do, and times from the scheduled send (no coordinated omission). Raw sockets, one write per request (httpx2 stalls ~40 ms per POST) |
| `summary.py` | Server-side numbers from the gateway's JSON log: `overhead_ms` on misses, upstream time, retries, failures, hit rate per feature, cost saved |
| `traffic.py` | Builds the replay traffic for the four apps (stand-in until they exist; assumptions in its `FEATURES` table) |
| `sweep.py` | Offline: precision and recall of semantic matching per similarity threshold, on labelled question pairs |
| `cache_check.py` | Was each cache hit's answer right for its request? Labels every hit and writes 100 random ones to a sheet for the human check |
| `pii_eval.py` | PII masking on an independent labelled set (ai4privacy) |
| `demo.sh` | The 2-minute demo: a provider dies under live traffic |

## Run (from `llm_gateway/`, services up)

    .venv/bin/gateway-admin create-app loadtest
    .venv/bin/gateway-admin create-key loadtest --name load > loadtest/key.txt
    .venv/bin/gateway-admin limits loadtest --rpm 10000000 --tpm 1000000000   # checked, never hit
    .venv/bin/gateway-admin budget loadtest --daily 100000 --monthly 1000000  # reserved, never hit
    .venv/bin/python loadtest/stub.py --port 9001 &  echo $! > /tmp/stub-a.pid
    .venv/bin/python loadtest/stub.py --port 9002 &
    LOG_JSON=true .venv/bin/uvicorn loadtest.app:app --port 8100 --workers 4 --no-access-log >> gw.log 2>&1 &

    .venv/bin/python loadtest/load.py --port 9001 --rate 200 --seconds 30          # direct baseline
    .venv/bin/python loadtest/load.py --port 8100 --rate 200 --seconds 60          # load test
    .venv/bin/python loadtest/load.py --port 8100 --rate 200 --seconds 90 \
        --kill $(cat /tmp/stub-a.pid) --kill-at 30                                 # fault test
    .venv/bin/python loadtest/summary.py gw.log

Warm up with a short run first, then empty `gw.log` (opened with `>>`, so `: > gw.log` is safe).
Restart stub-a after a fault test. Don't edit files during a run: an editor's type checker
re-checking them took enough CPU to push the added latency p95 from 27 ms to 290 ms.

Replay, cache correctness and PII (the data are fetched from Hugging Face on first use and not
kept in the repo):

    for app in regulatory-rag careerpilot blog-writer voice-agent; do
        .venv/bin/gateway-admin create-app $app
        echo "$app $(.venv/bin/gateway-admin create-key $app --name replay | grep -o 'gwk_\S*')" >> loadtest/keys.txt
    done
    .venv/bin/gateway-admin cache regulatory-rag answer --mode semantic --scope app --similarity 0.96
    .venv/bin/python loadtest/traffic.py --qqp qqp.jsonl --out traffic.jsonl
    .venv/bin/python loadtest/sweep.py qqp.jsonl
    .venv/bin/python loadtest/load.py --port 8100 --traffic traffic.jsonl --speed 10 \
        --key-file loadtest/keys.txt --out replay.jsonl
    .venv/bin/python loadtest/summary.py gw.log
    (cd loadtest && ../.venv/bin/python cache_check.py ../traffic.jsonl ../replay.jsonl --sheet ../hits.csv)
    .venv/bin/python loadtest/pii_eval.py --data pii.jsonl

Purge the four apps' caches (`gateway-admin purge-cache <app>`) before each replay.

## Results (2026-11-16)

Setup: one laptop (Ryzen 7 5700U, 8 cores / 16 threads, 15 W) runs the gateway, both stubs,
Postgres, Redis and the generator. The stub answers 30 tokens: first after 250 ms, then one
every 25 ms (~1 s per call, so ~200 calls in flight at 200 req/s). Half the requests stream.
Every request is a new question at temperature 0, so each one is an exact-cache miss that
also stores its answer.

**Load test: 200 req/s for 60 s (12,000 requests).**

| | Direct to stub | Gateway, 2 workers | Gateway, 4 workers |
|---|---|---|---|
| Succeeded | 100% | 99.49% | **100%** |
| Server overhead p50 / p95 / p99 | | 75 / 164 / 245 ms | **5.7 / 15.3 / 36 ms** |
| Non-stream latency p50 / p95 | 978 / 980 ms | 1208 / 1446 ms | 995 / 1040 ms |
| Stream latency p50 / p95 | 996 / 999 ms | 1252 / 1502 ms | 1013 / 1035 ms |
| First token p50 / p95 | 252 / 254 ms | 474 / 710 ms | 265 / 286 ms |

- Target "added latency p95 < 30 ms" (gateway time excluding the model's): **met with 4 workers,
  15.3 ms**. Seen from the client the gateway adds more at p95: +32 ms to the first token,
  +36 ms (stream) and +60 ms (non-stream) to the whole answer. That gap is time the in-app clock
  can't see: uvicorn parsing and event-loop queueing before the middleware starts, and loop lag
  while reading the upstream.
- Target "≥ 200 req/s on one small server": **met with 4 workers**, not with 2. With 2 workers
  both sat at 100% CPU (~10 ms of CPU per request). Event-loop lag then pushed Redis calls past
  their 0.25 s timeout. Budgets failed closed (13 × 503 `budget_unavailable`), and the cache
  failed open (41 × `unavailable`).
- Where the CPU goes (cProfile, one worker): about 40% is the Python HTTP stack reading the
  upstream SSE stream one chunk at a time (httpx2 → httpcore2 → h11 → anyio). Starlette's
  per-chunk relay to the client and FastAPI's middleware layers take most of the rest. The
  earlier benches (Topics 7–13) used an in-process fake provider, so they never paid for this.
  That's why they showed ~2 ms.
- The httpx2 40 ms stall (notes/tcp-stall.md) didn't appear against this stub: non-stream
  upstream time p50 was 983 ms against 975 ms configured.

**Fault test: 200 req/s for 90 s (18,000 requests), stub-a SIGKILLed at 30 s, 4 workers.**

| | |
|---|---|
| Succeeded | **99.594%** (17,927 / 18,000); target ≥ 99.5% |
| Failed | 72 streams that were already sending stub-a's tokens when it died (`outcome=error`, `connection`), plus 1 × 503 `budget_unavailable` |
| Recovered | 133 calls retried after the kill; every non-stream call and every stream still waiting for its first token fell back to stub-b |
| Circuit | opened in all 4 workers within 2 ms of the kill, then re-opened after each failed trial: 12 openings, cooldowns 10 s → 20 s → 40 s (from the log) |
| Overhead during the test | p95 17.0 ms, p99 74 ms (the retry burst at the kill) |

The pass depends on the length of the window. The failures are the streams that were in flight
on the dead provider, and that number is fixed (about rate × stream share × time past the first
token ≈ 75). So the same outage scores 99.4% over 60 s and 99.73% over 180 s. A stream can't
fall back once it has sent tokens: the client already has part of one model's answer.

**Caveats.** Everything shares one 15 W laptop, so the generator and the stubs take CPU the
gateway would have on a server. The stub returns fixed tokens, so guardrail scans see short,
clean text. Traffic is synthetic: cache hit rate and cost saved need the replayed traffic
dataset (next part), so this run measures misses only.

**Replay: 11,758 requests of four apps' traffic at 10× speed (~196 req/s, 4 workers).**

The apps don't exist yet, so `traffic.py` stands in for their recorded traffic. Only
regulatory-rag's questions repeat across users. They're real questions from Quora Question
Pairs (QQP), whose pairs people labelled duplicate or not. Which question gets asked follows a
Zipf law (alpha 0.8, the low end of what search query logs show). The other features are new
every time, except careerpilot users re-running a match (15%). Tiers per feature: rag answer
and blog outline on standard, match and voice on lite, cover letter and draft on pro.

| | Result | Target |
|---|---|---|
| Cache hit rate | **19.6%**: regulatory-rag answer 51%, careerpilot match 10.2%, the rest 0 (too random to cache: temperature > 0.5) | ≥ 20% |
| Cost vs every request on the best model | **52.9% lower**; routing alone 49.5% | ≥ 40% lower |
| Added latency on misses p50 / p95 / p99 | 1.8 / **26.6** / 66 ms (non-stream p95 11.3, stream p95 31.1: rag answers also embed the question for the semantic lookup) | p95 < 30 ms |
| Cache correctness | **99.74%** of the hits QQP labels (99.48% if every unlabelled one is wrong): 2,264 same text, 32 true paraphrases, 6 QQP calls different, 6 unlabelled. Human check of 100 random hits: pending (`hits.csv`) | ≥ 98% |

Both the hit rate and the cost saved follow from the stand-in's assumptions: how often
questions repeat, and which tier each feature uses. The real numbers come from the apps'
recorded traffic. The cost saving is mostly routing. Whether the cheaper tiers are good
enough is the "quality kept" check, which needs each app's own evals.

**Semantic matching on look-alike questions (sweep.py, 1,996 QQP pairs the replay doesn't use):**

| Threshold | 0.80 | 0.85 | 0.90 | 0.94 | 0.96 | 0.98 |
|---|---|---|---|---|---|---|
| Precision (match was a true duplicate) | 0.68 | 0.73 | 0.77 | 0.83 | 0.86 | 0.88 |
| Recall (duplicates matched) | 0.70 | 0.54 | 0.37 | 0.22 | 0.13 | 0.05 |

No threshold reaches 98%. The replay's cache is correct only because 98% of its hits are the
same text. Its 45 paraphrase hits were right 32 times out of 38 labelled, about 84%, which
matches the sweep. Some of QQP's "different" pairs read like the same question ("Is there an
app that lets you view private Instagram profiles?" asked two ways), so its labels are noisy.
The human check settles the sampled hits. Semantic matching adds 0.4% of traffic as hits and
carries all of the risk. Keep it off where a wrong answer costs more than a model call.

**PII masking on an independent set (pii_eval.py: 200 ai4privacy messages with emails or
phone numbers, 11 regions):** 67% of messages fully masked. Emails 97.3%: the misses have
non-ASCII letters before the @. Phones 48.8%. The misses are numbers written with the `00`
international prefix, with a leading trunk `0`, or in groupings that fit no real numbering plan
(this dataset's numbers are generated). The detector is built for Indian numbers and for any
number written with a +. The 100% from Topic 12 came from a set written in the same formats,
so this is the real figure. Target ≥ 99%: not met.
