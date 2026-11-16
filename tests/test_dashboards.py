"""The dashboards and alert rules in deploy/ against the code they read. Grafana and Prometheus
show a renamed metric or label as an empty panel, or as an alert that never fires, so here
every metric and label a query names must exist in observability/metrics.py, and every ledger
query must run on the real schema (that part needs TEST_DATABASE_URL, as test_queries.py).
The alert rules' behaviour is tested by promtool: deploy/prometheus/alerts.test.yml."""

import json
import os
import re
from collections.abc import AsyncGenerator, Iterator
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from prometheus_client import Counter, Histogram
from prometheus_client.metrics import MetricWrapperBase
from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from llm_gateway.db import apps, metadata, usage_daily
from llm_gateway.observability import metrics

DEPLOY = Path(__file__).parents[1] / "deploy"
GRAFANA = DEPLOY / "grafana"
DASHBOARDS = {p.stem: json.loads(p.read_text()) for p in (GRAFANA / "dashboards").glob("*.json")}
DATASOURCES = yaml.safe_load((GRAFANA / "provisioning/datasources/datasources.yml").read_text())
ALERTS = yaml.safe_load((DEPLOY / "prometheus/alerts.yml").read_text())

# Added by Prometheus to every scraped series.
TARGET_LABELS = frozenset({"job", "instance"})
OTHER_SERIES = {
    "up": frozenset[str](),
    "ALERTS": frozenset({"alertname", "alertstate", "severity", "app", "provider", "model"}),
    "process_cpu_seconds_total": frozenset[str](),
    "process_resident_memory_bytes": frozenset[str](),
}

SELECTOR = re.compile(r"\b(gateway_\w+|process_\w+|up|ALERTS)\b(?:\s*\{([^}]*)\})?")
MATCHER = re.compile(r"(\w+)\s*(?:=~|!~|!=|=)\s*\"")
GROUPING = re.compile(r"\b(?:by|without)\s*\(([^)]*)\)")
LEGEND = re.compile(r"\{\{\s*(\w+)\s*\}\}")
ANNOTATION = re.compile(r"\$labels\.(\w+)")


def exported_series() -> dict[str, frozenset[str]]:
    """Every series name the gateway exports, with its label names."""
    series = dict(OTHER_SERIES)
    for metric in vars(metrics).values():
        if not isinstance(metric, MetricWrapperBase):
            continue
        name: str = metric._name  # pyright: ignore[reportPrivateUsage]
        labels = frozenset[str](metric._labelnames)  # pyright: ignore[reportPrivateUsage]
        if isinstance(metric, Counter):
            series[f"{name}_total"] = labels
        elif isinstance(metric, Histogram):
            series[f"{name}_bucket"] = labels | {"le"}
            series[f"{name}_count"] = series[f"{name}_sum"] = labels
        else:
            series[name] = labels
    return {name: labels | TARGET_LABELS for name, labels in series.items()}


SERIES = exported_series()


def problems(expr: str, legend_labels: set[str]) -> list[str]:
    """What in a PromQL expression names a series or label that doesn't exist."""
    found: list[str] = []
    available: set[str] = set()
    for name, matchers in SELECTOR.findall(expr):
        if name not in SERIES:
            found.append(f"unknown series {name}")
            continue
        available |= SERIES[name]
        for label in MATCHER.findall(matchers):
            if label not in SERIES[name]:
                found.append(f"{name} has no label {label}")
    grouped = {label.strip() for group in GROUPING.findall(expr) for label in group.split(",")}
    grouped.discard("")
    found += [f"grouping by unknown label {label}" for label in grouped - available]
    # A legend or annotation can name only what the outermost aggregation keeps.
    kept = grouped if grouped else available
    found += [f"legend names {label}, which the query drops" for label in legend_labels - kept]
    return found


def panels(dashboard: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for panel in dashboard["panels"]:
        if panel["type"] != "row":
            yield panel


def targets(datasource: str) -> Iterator[tuple[str, dict[str, Any]]]:
    for name, dashboard in DASHBOARDS.items():
        for panel in panels(dashboard):
            for target in panel["targets"]:
                if target["datasource"]["uid"] == datasource:
                    yield f"{name}: {panel['title']}", target


def test_both_dashboards_are_there() -> None:
    assert sorted(DASHBOARDS) == ["overview", "spend"]
    assert len({d["uid"] for d in DASHBOARDS.values()}) == len(DASHBOARDS)


@pytest.mark.parametrize("name", sorted(DASHBOARDS))
def test_panels_have_unique_ids_and_dont_overlap(name: str) -> None:
    dashboard = DASHBOARDS[name]
    ids = [p["id"] for p in dashboard["panels"]]
    assert len(ids) == len(set(ids))
    cells: dict[tuple[int, int], str] = {}
    for panel in dashboard["panels"]:
        g = panel["gridPos"]
        assert g["x"] + g["w"] <= 24, panel["title"]
        for x in range(g["x"], g["x"] + g["w"]):
            for y in range(g["y"], g["y"] + g["h"]):
                assert (x, y) not in cells, f"{panel['title']} overlaps {cells[(x, y)]}"
                cells[(x, y)] = panel["title"]


def test_every_query_uses_a_provisioned_data_source() -> None:
    provisioned = {d["uid"]: d["type"] for d in DATASOURCES["datasources"]}
    for dashboard in DASHBOARDS.values():
        for panel in panels(dashboard):
            assert provisioned[panel["datasource"]["uid"]] == panel["datasource"]["type"]
            for target in panel["targets"]:
                assert target["datasource"] == panel["datasource"], panel["title"]
        for variable in dashboard["templating"]["list"]:
            if "datasource" in variable:
                assert variable["datasource"]["uid"] in provisioned


def test_dashboard_queries_name_only_exported_series_and_labels() -> None:
    checked = 0
    for where, target in targets("prometheus"):
        legend = set(LEGEND.findall(target.get("legendFormat", "")))
        assert problems(target["expr"], legend) == [], where
        checked += 1
    assert checked > 30


def test_alert_rules_name_only_exported_series_and_labels() -> None:
    rules = [rule for group in ALERTS["groups"] for rule in group["rules"]]
    assert len(rules) == 9
    for rule in rules:
        texts = rule["annotations"].values()
        named = {label for text in texts for label in ANNOTATION.findall(text)}
        assert problems(rule["expr"], named) == [], rule["alert"]


def test_the_check_catches_renames() -> None:
    assert problems("sum(rate(gateway_request_total[5m]))", set()) == [
        "unknown series gateway_request_total"
    ]
    assert problems('rate(gateway_cache_requests_total{results="miss"}[5m])', set()) == [
        "gateway_cache_requests_total has no label results"
    ]
    assert problems("sum by (provider) (gateway_circuit_state)", {"model"}) == [
        "legend names model, which the query drops"
    ]
    assert problems("sum by (route) (rate(gateway_llm_tokens_total[5m]))", set()) == [
        "grouping by unknown label route"
    ]


# ---------------------------------------------------------------- the ledger's queries

URL = os.environ.get("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(URL is None, reason="set TEST_DATABASE_URL")

# Grafana's macros and variables, as Grafana fills them in: the whole ledger, apps a and b.
MACROS = {
    "$__timeFrom()": "'2000-01-01T00:00:00Z'",
    "$__timeTo()": "'2100-01-01T00:00:00Z'",
    "${app:sqlstring}": "'a','b'",
    "${budget_tz}": "UTC",
}


def fill(query: str) -> str:
    for macro, value in MACROS.items():
        query = query.replace(macro, value)
    assert "$" not in query, f"unknown macro or variable in {query}"
    return query


def ledger_queries() -> Iterator[tuple[str, str]]:
    for where, target in targets("ledger"):
        yield where, target["rawSql"]
    for name, dashboard in DASHBOARDS.items():
        for variable in dashboard["templating"]["list"]:
            if variable.get("datasource", {}).get("uid") == "ledger":
                yield f"{name}: ${variable['name']}", variable["query"]


@pytest.fixture
async def engine() -> AsyncGenerator[AsyncEngine]:
    assert URL is not None
    engine = create_async_engine(URL)
    async with engine.begin() as conn:
        await conn.run_sync(metadata.drop_all)
        await conn.run_sync(metadata.create_all)
        today = datetime.now(UTC).date()
        await conn.execute(
            insert(apps),
            [
                {"id": "a", "daily_budget_usd": Decimal(1), "monthly_budget_usd": Decimal(10)},
                {"id": "b", "daily_budget_usd": None, "monthly_budget_usd": None},  # no budget
                {"id": "c", "daily_budget_usd": Decimal(1), "monthly_budget_usd": None},
            ],
        )
        await conn.execute(
            insert(usage_daily),
            [
                usage("a", today, usd=0.5),
                usage("a", today - timedelta(days=1), usd=0.25),
                usage("a", today - timedelta(days=40), usd=3),
                usage("b", today, usd=1, hits=3, saved_usd=1),
                usage("c", today, usd=7),
            ],
        )
    yield engine
    await engine.dispose()


def usage(
    app: str, day: date, *, usd: float, hits: int = 0, saved_usd: float = 0
) -> dict[str, Any]:
    return {
        "app_id": app,
        "day": day,
        "feature": "chat",
        "provider": "ollama",
        "model": "llama3.2",
        "requests": 1,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "cost_nano_usd": int(usd * 10**9),
        "cache_hits": hits,
        "saved_nano_usd": int(saved_usd * 10**9),
    }


async def run(engine: AsyncEngine, query: str) -> list[dict[str, Any]]:
    async with engine.connect() as conn:
        result = await conn.exec_driver_sql(fill(query))
        return [dict(r._mapping) for r in result]  # pyright: ignore[reportPrivateUsage]


def query(dashboard: str, title: str) -> str:
    [panel] = [p for p in panels(DASHBOARDS[dashboard]) if p["title"] == title]
    return panel["targets"][0]["rawSql"]


@needs_postgres
@pytest.mark.anyio
async def test_every_ledger_query_runs_on_the_schema(engine: AsyncEngine) -> None:
    queries = list(ledger_queries())
    assert len(queries) > 10
    for where, sql in queries:
        try:
            await run(engine, sql)
        except Exception as e:
            pytest.fail(f"{where}: {e}")


@needs_postgres
@pytest.mark.anyio
async def test_budgets_show_todays_and_this_months_spend_against_the_caps(
    engine: AsyncEngine,
) -> None:
    today = datetime.now(UTC).date()
    # Yesterday is in this month unless today is the 1st; 40 days ago never is.
    month = Decimal("0.75") if (today - timedelta(days=1)).month == today.month else Decimal("0.5")
    [a] = await run(engine, query("spend", "Budgets"))
    assert a == {
        "app": "a",
        "daily_budget": Decimal(1),
        "spent_today": Decimal("0.5"),
        "daily_used": Decimal("0.5"),
        "monthly_budget": Decimal(10),
        "spent_this_month": month,
        "monthly_used": month / 10,
    }


@needs_postgres
@pytest.mark.anyio
async def test_spend_and_savings_count_the_selected_apps_only(engine: AsyncEngine) -> None:
    [spend] = await run(engine, query("spend", "Spend"))
    assert spend["spend"] == Decimal("4.75")  # a: 0.5 + 0.25 + 3, b: 1; c isn't selected
    [saved] = await run(engine, query("spend", "Cost saved by cache"))
    assert saved["saved_share"] == pytest.approx(1 / 5.75)
    [hits] = await run(engine, query("spend", "Answered from cache"))
    assert hits["hit_share"] == pytest.approx(3 / 7)  # 3 hits, 4 model calls
