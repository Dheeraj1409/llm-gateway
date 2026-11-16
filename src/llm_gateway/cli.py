"""gateway-admin: manage apps and keys until the admin page exists (Topic 15).

    gateway-admin create-app blog-writer
    gateway-admin create-key blog-writer --name prod
    gateway-admin list-keys [blog-writer]
    gateway-admin revoke-key <key-id>
    gateway-admin limits blog-writer [--rpm 600] [--tpm 200000] [--user-rpm 60] [--user-tpm none]
    gateway-admin budget blog-writer [--daily 5] [--monthly 100|none]
    gateway-admin route blog-writer [summarize] [--model lite|none]
                                    [--experiment llama3.2|none] [--percent 10]

`limits` shows the app's rate limits and changes the ones given; "none" removes a limit.
`budget` does the same for its budgets (US dollars), and shows its spend in each period.
`route` shows the app's routing rules and changes the feature's: --model replaces the model
the requests name; --experiment sends --percent of the feature's users to another model
(--percent alone ramps an experiment up or down).

Rotating a key without downtime: create a second key, deploy the app with it, wait until
list-keys shows the old key's last use stop moving, then revoke the old key.
"""

import argparse
import asyncio
import sys
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from llm_gateway.auth import queries
from llm_gateway.config import get_settings
from llm_gateway.db import make_engine
from llm_gateway.limits import ledger
from llm_gateway.limits.budget import periods, usd
from llm_gateway.routing import queries as routing
from llm_gateway.routing.catalog import build_catalog
from llm_gateway.routing.rules import Experiment, RoutingRule


def main() -> None:
    sys.exit(asyncio.run(_run(_parser().parse_args())))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gateway-admin")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("create-app").add_argument("app_id", help="a slug, e.g. blog-writer")
    create_key = commands.add_parser("create-key")
    create_key.add_argument("app_id")
    create_key.add_argument("--name", default="default", help="a label, e.g. prod")
    commands.add_parser("list-keys").add_argument("app_id", nargs="?")
    commands.add_parser("revoke-key").add_argument("key_id", type=UUID)
    limits = commands.add_parser("limits", help="per minute; user limits apply to each user")
    limits.add_argument("app_id")
    for name in _LIMIT_FLAGS:
        limits.add_argument(f"--{name.replace('_', '-')}", type=_limit, default=_UNCHANGED)
    budget = commands.add_parser("budget", help="in US dollars per day and per month")
    budget.add_argument("app_id")
    for period in _BUDGET_FLAGS:
        budget.add_argument(f"--{period}", type=_dollars, default=_UNCHANGED)
    route = commands.add_parser("route", help="which model each feature of an app uses")
    route.add_argument("app_id")
    route.add_argument("feature", nargs="?")
    route.add_argument("--model", type=_model, default=_UNCHANGED, help="a tier, a model, none")
    route.add_argument("--experiment", type=_model, default=_UNCHANGED)
    route.add_argument("--percent", type=_percent, default=_UNCHANGED, help="1-99")
    return parser


_LIMIT_FLAGS = ("rpm", "tpm", "user_rpm", "user_tpm")
_BUDGET_FLAGS = ("daily", "monthly")
_UNCHANGED = object()
_MAX_BUDGET = Decimal(10) ** 10  # apps.*_budget_usd is numeric(16, 6)


def _limit(value: str) -> int | None:
    if value == "none":
        return None
    if not value.isdigit() or int(value) == 0:
        raise argparse.ArgumentTypeError("a positive integer or 'none'")
    return int(value)


def _dollars(value: str) -> Decimal | None:
    if value == "none":
        return None
    try:
        amount = Decimal(value.removeprefix("$"))
    except InvalidOperation:
        amount = Decimal(0)
    if not 0 < amount < _MAX_BUDGET or amount != amount.quantize(Decimal("0.000001")):
        raise argparse.ArgumentTypeError("US dollars above 0, at most 6 decimals, or 'none'")
    return amount


def _model(value: str) -> str | None:
    if value == "none":
        return None
    if value not in (names := build_catalog(get_settings()).names()):
        raise argparse.ArgumentTypeError(f"one of: {', '.join(sorted(names))}, none")
    return value


def _percent(value: str) -> int:
    if not value.isdigit() or not 1 <= int(value) <= 99:
        raise argparse.ArgumentTypeError("an integer from 1 to 99")
    return int(value)


async def _run(args: argparse.Namespace) -> int:
    engine = make_engine(get_settings())
    try:
        return await _command(engine, args)
    except IntegrityError as e:  # duplicate app, id not a slug, unknown app
        print(f"error: {e.orig}", file=sys.stderr)
        return 1
    finally:
        await engine.dispose()


async def _command(engine: AsyncEngine, args: argparse.Namespace) -> int:
    match args.command:
        case "create-app":
            await queries.create_app(engine, args.app_id)
            print(f"created app {args.app_id}")
        case "create-key":
            key_id, secret = await queries.create_key(engine, args.app_id, args.name)
            print(
                f"key id: {key_id}\nkey:    {secret}\nStore the key now: it can't be shown again."
            )
        case "list-keys":
            for k in await queries.list_keys(engine, args.app_id):
                status = f"revoked {k.revoked_at:%Y-%m-%d %H:%M}" if k.revoked_at else "active"
                used = f"{k.last_used_at:%Y-%m-%d %H:%M}" if k.last_used_at else "never"
                print(
                    f"{k.id}  {k.app_id:<16} {k.prefix}…  {k.name:<10} last used {used}  {status}"
                )
        case "revoke-key":
            if not await queries.revoke_key(engine, args.key_id):
                print("error: no active key with that id", file=sys.stderr)
                return 1
            ttl = get_settings().auth_cache_ttl_s
            print(f"revoked; gateway processes stop accepting it within {ttl:g} s")
        case "limits":
            changes = {n: v for n in _LIMIT_FLAGS if (v := getattr(args, n)) is not _UNCHANGED}
            limits = await queries.set_limits(engine, args.app_id, changes)
            if limits is None:
                print(f"error: no app {args.app_id!r}", file=sys.stderr)
                return 1
            print("  ".join(f"{n} {v or 'none'}" for n, v in asdict(limits).items()))
            if changes:
                ttl = get_settings().auth_cache_ttl_s
                print(f"gateway processes apply the change within {ttl:g} s")
        case "budget":
            return await _budget(engine, args)
        case "route":
            return await _route(engine, args)
        case _:
            raise AssertionError(args.command)
    return 0


async def _budget(engine: AsyncEngine, args: argparse.Namespace) -> int:
    settings = get_settings()
    changes = {p: v for p in _BUDGET_FLAGS if (v := getattr(args, p)) is not _UNCHANGED}
    budgets = await queries.set_budgets(engine, args.app_id, changes)
    if budgets is None:
        print(f"error: no app {args.app_id!r}", file=sys.stderr)
        return 1
    current = periods(datetime.now(ZoneInfo(settings.budget_timezone)))
    spent = await ledger.spent(engine, args.app_id, current)
    for period, cap, amount in zip(current, (budgets.daily, budgets.monthly), spent, strict=True):
        cap_text = "none" if cap is None else usd(cap)
        print(f"{period.name:<8} {cap_text:<12} spent {usd(amount)} in {period.label}")
    print(f"(periods in {settings.budget_timezone}; spend as the ledger has it, up to ~1 s behind)")
    if changes:
        print(f"gateway processes apply the change within {settings.auth_cache_ttl_s:g} s")
    return 0


async def _route(engine: AsyncEngine, args: argparse.Namespace) -> int:
    rules = await routing.list_rules(engine, args.app_id)
    changing = any(v is not _UNCHANGED for v in (args.model, args.experiment, args.percent))
    if args.feature is None:
        if changing:
            print("error: name the feature to change", file=sys.stderr)
            return 1
        for feature, rule in rules.items():
            print(_describe(feature, rule))
        return 0
    if not changing:
        print(_describe(args.feature, rules.get(args.feature, RoutingRule())))
        return 0
    try:
        rule = _changed(rules.get(args.feature, RoutingRule()), args)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    await routing.set_rule(engine, args.app_id, args.feature, rule)
    print(_describe(args.feature, rule))
    print(f"gateway processes apply the change within {get_settings().auth_cache_ttl_s:g} s")
    return 0


def _changed(old: RoutingRule, args: argparse.Namespace) -> RoutingRule:
    model = old.model if args.model is _UNCHANGED else args.model
    experiment, percent = old.experiment, args.percent
    if args.experiment is None:
        experiment = None
    elif args.experiment is not _UNCHANGED:
        if percent is _UNCHANGED:
            if experiment is None:
                raise ValueError("a new experiment needs --percent")
            percent = experiment.percent
        experiment = Experiment(args.experiment, percent)
    elif percent is not _UNCHANGED:
        if experiment is None:
            raise ValueError("the feature has no experiment; add --experiment")
        experiment = Experiment(experiment.model, percent)
    return RoutingRule(model, experiment)


def _describe(feature: str, rule: RoutingRule) -> str:
    text = f"{feature:<16} model {rule.model or '(as requested)'}"
    if (e := rule.experiment) is not None:
        text += f"  experiment {e.model} for {e.percent}% of users"
    return text
