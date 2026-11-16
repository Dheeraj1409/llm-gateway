# Dashboards and alerts

| File | What |
|---|---|
| `prometheus/prometheus.yml` | Scrapes the gateway's `/metrics` every 5 s |
| `prometheus/alerts.yml` | Alert rules: gateway down, 5xx rate, added latency, provider errors, model out of rotation, fail-open limits and cache, budget checks failing, budget at 80% |
| `prometheus/alerts.test.yml` | promtool unit tests for every alert |
| `grafana/dashboards/overview.json` | **LLM Gateway**: traffic, latency (p50/p95, time to first word), added latency, provider errors and circuits, blocked requests by reason, cache hit rate and savings, spend, guardrails, limits (Prometheus) |
| `grafana/dashboards/spend.json` | **LLM Gateway: spend**: cost per app/feature/model per day, budgets, top-spending features, cache savings (Postgres ledger) |
| `grafana/provisioning/` | Data sources and the dashboard folder, loaded at Grafana's start |
| `postgres/ledger-reader.sql` | Grafana's read-only Postgres login |
| `haproxy/haproxy.cfg` | Load balancer for the `replicas` profile: two gateway copies, liveness checks, least-connections, retries only on connection failure |

Two data sources, on purpose. Prometheus answers "what is happening now": rates, percentiles,
errors, per process. Money comes from the usage ledger (`usage_daily`), the record the budgets
are rebuilt from: exact, kept for as long as Postgres keeps it, and split into days in
`BUDGET_TIMEZONE`. Prometheus counters lose the increments since the last scrape when a
process dies, `increase()` extrapolates, and retention is 15 days.

## Run it (local)

From `llm_gateway/`, with the gateway on uvicorn's default `127.0.0.1:8000`:

    DOCKER_API_VERSION=1.44 docker compose --profile monitoring up -d
    # once per database, after `alembic upgrade head`:
    DOCKER_API_VERSION=1.44 docker compose exec -T postgres psql -U gateway -d gateway < deploy/postgres/ledger-reader.sql

- Grafana: http://127.0.0.1:3000 (anonymous viewer; `admin`/`admin` to administer)
- Prometheus: http://127.0.0.1:9090 (firing alerts at `/alerts`)

Prometheus and Grafana use the host network to reach the gateway on the host, and listen on
127.0.0.1 only. That works on Linux; Docker Desktop needs host networking turned on.

The spend dashboard's hidden `budget_tz` variable must equal the gateway's `BUDGET_TIMEZONE`.

## Check it

    DOCKER_API_VERSION=1.44 docker run --rm -v "$PWD/deploy/prometheus:/w:ro" -w /w \
        --entrypoint promtool prom/prometheus:v3.15.1 check config prometheus.yml
    DOCKER_API_VERSION=1.44 docker run --rm -v "$PWD/deploy/prometheus:/w:ro" -w /w \
        --entrypoint promtool prom/prometheus:v3.15.1 test rules alerts.test.yml

`tests/test_dashboards.py` checks that every metric and label the dashboards and alerts name
exists in `observability/metrics.py`, and runs every ledger query against the schema.

## Change a dashboard

Grafana won't save over a provisioned dashboard. Edit it in Grafana, then export it
(Share > Export > JSON) over the file here and run the tests.

## A real deployment differs in

- Scrape targets: one per gateway process, from service discovery instead of a static list.
- Alertmanager to deliver the alerts (Slack, email, a pager), routing budget alerts to the
  app's owner by the `app` label. Without it, firing alerts show in Prometheus and on the
  overview dashboard only.
- The reader's password from a secret, TLS to Postgres (`sslmode=verify-full`), and Grafana
  behind single sign-on with anonymous access off.
