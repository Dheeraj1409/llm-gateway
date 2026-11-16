"""gateway-admin: manage the gateway from a shell. The admin page (admin/) does most of the same;
admin keys are made here only.

    gateway-admin create-admin-key --name dheeraj
    gateway-admin list-admin-keys
    gateway-admin revoke-admin-key <key-id>
    gateway-admin create-app blog-writer
    gateway-admin create-key blog-writer --name prod
    gateway-admin list-keys [blog-writer]
    gateway-admin revoke-key <key-id>
    gateway-admin limits blog-writer [--rpm 600] [--tpm 200000] [--user-rpm 60] [--user-tpm none]
    gateway-admin budget blog-writer [--daily 5] [--monthly 100|none]
    gateway-admin route blog-writer [summarize] [--model lite|none]
                                    [--experiment llama3.2|none] [--percent 10]
    gateway-admin cache blog-writer [faq] [--mode off|exact|semantic] [--scope user|app]
                                    [--similarity 0.95] [--ttl 3600] [--reset]
    gateway-admin purge-cache blog-writer [faq]
    gateway-admin guardrails blog-writer [draft] [--pii mask|off] [--restore on|off]
                                         [--injection off|flag|block]
                                         [--deny "salary of" --deny ...] [--no-deny]
                                         [--leaks off|flag|redact|block]
                                         [--format off|flag|reprompt] [--reset]
    gateway-admin request-log blog-writer [--days 7|none]
    gateway-admin fetch-embedder

`request-log` shows how many days the request log keeps the app's chat requests (masked) for
the admin page to show and replay, and changes it; "none" stops keeping them, and deletes the
ones kept within the hour.
`limits` shows the app's rate limits and changes the ones given; "none" removes a limit.
`budget` does the same for its budgets (US dollars), and shows its spend in each period.
`route` shows the app's routing rules and changes the feature's: --model replaces the model
the requests name; --experiment sends --percent of the feature's users to another model
(--percent alone ramps an experiment up or down).
`cache` shows the app's cache rules and changes the feature's (cache/policy.py); --reset puts it
back to the default. `purge-cache` deletes the app's cached answers, or one feature's, at once.
`guardrails` shows the app's guardrail rules and changes the feature's (guardrails/policy.py);
each --deny adds a phrase to the feature's list, --no-deny empties it first.
`fetch-embedder` downloads the semantic cache's model to CACHE_EMBEDDER_DIR.

Rotating a key without downtime: create a second key, deploy the app with it, wait until
list-keys shows the old key's last use stop moving, then revoke the old key.
"""

import argparse
import asyncio
import sys
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

from redis.asyncio import Redis
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from llm_gateway.admin import queries as admin_queries
from llm_gateway.auth import queries
from llm_gateway.cache import embedder
from llm_gateway.cache import queries as caching
from llm_gateway.cache.policy import DEFAULT_POLICY, MAX_TTL_S, CachePolicy
from llm_gateway.cache.store import CacheStore
from llm_gateway.config import get_settings
from llm_gateway.db import MAX_LOG_DAYS, make_engine
from llm_gateway.guardrails import queries as guarding
from llm_gateway.guardrails.policy import (
    DEFAULT_GUARDRAILS,
    MAX_DENY_PHRASES,
    MAX_PHRASE_CHARS,
    GuardrailPolicy,
)
from llm_gateway.guardrails.scan import normalize_phrase
from llm_gateway.limits import ledger
from llm_gateway.limits.budget import periods, usd
from llm_gateway.routing import queries as routing
from llm_gateway.routing.catalog import build_catalog
from llm_gateway.routing.rules import Experiment, RoutingRule


def main() -> None:
    args = _parser().parse_args()
    if args.command == "fetch-embedder":
        directory = get_settings().cache_embedder_dir
        embedder.fetch(directory)
        print(f"{embedder.MODEL_REPO} at {embedder.MODEL_REVISION[:12]} is in {directory}")
        sys.exit(0)
    sys.exit(asyncio.run(_run(args)))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gateway-admin")
    commands = parser.add_subparsers(dest="command", required=True)
    create_admin = commands.add_parser("create-admin-key", help="for the admin page")
    create_admin.add_argument("--name", required=True, help="whose key, e.g. dheeraj")
    commands.add_parser("list-admin-keys")
    commands.add_parser("revoke-admin-key").add_argument("key_id", type=UUID)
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
    cache = commands.add_parser("cache", help="how each feature of an app is cached")
    cache.add_argument("app_id")
    cache.add_argument("feature", nargs="?")
    cache.add_argument("--mode", choices=("off", "exact", "semantic"), default=_UNCHANGED)
    cache.add_argument("--scope", choices=("user", "app"), default=_UNCHANGED)
    cache.add_argument("--similarity", type=_similarity, default=_UNCHANGED, help="0-1, cosine")
    cache.add_argument("--ttl", type=_ttl, default=_UNCHANGED, help="seconds")
    cache.add_argument("--reset", action="store_true", help="back to the default")
    purge = commands.add_parser("purge-cache", help="delete cached answers now")
    purge.add_argument("app_id")
    purge.add_argument("feature", nargs="?")
    guard = commands.add_parser("guardrails", help="what each feature checks in its requests")
    guard.add_argument("app_id")
    guard.add_argument("feature", nargs="?")
    guard.add_argument("--pii", choices=("mask", "off"), default=_UNCHANGED)
    guard.add_argument("--restore", choices=("on", "off"), default=_UNCHANGED)
    guard.add_argument("--injection", choices=("off", "flag", "block"), default=_UNCHANGED)
    guard.add_argument("--deny", type=_phrase, action="append", help="a phrase to refuse")
    guard.add_argument("--no-deny", action="store_true", help="empty the deny list")
    guard.add_argument("--leaks", choices=("off", "flag", "redact", "block"), default=_UNCHANGED)
    guard.add_argument("--format", choices=("off", "flag", "reprompt"), default=_UNCHANGED)
    guard.add_argument("--reset", action="store_true", help="back to the default")
    log = commands.add_parser("request-log", help="how many days the app's requests are kept")
    log.add_argument("app_id")
    log.add_argument("--days", type=_days, default=_UNCHANGED, help=f"1-{MAX_LOG_DAYS}, none")
    commands.add_parser("fetch-embedder", help="download the semantic cache's model")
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


def _similarity(value: str) -> float:
    try:
        similarity = float(value)
    except ValueError:
        similarity = 0.0
    if not 0 < similarity <= 1:
        raise argparse.ArgumentTypeError("a number above 0, at most 1")
    return similarity


def _ttl(value: str) -> int:
    if not value.isdigit() or not 1 <= int(value) <= MAX_TTL_S:
        raise argparse.ArgumentTypeError(f"seconds, from 1 to {MAX_TTL_S}")
    return int(value)


def _phrase(value: str) -> str:
    phrase = normalize_phrase(value)
    if not 0 < len(phrase) <= MAX_PHRASE_CHARS:
        raise argparse.ArgumentTypeError(f"1 to {MAX_PHRASE_CHARS} characters")
    return phrase


def _days(value: str) -> int | None:
    if value == "none":
        return None
    if not value.isdigit() or not 1 <= int(value) <= MAX_LOG_DAYS:
        raise argparse.ArgumentTypeError(f"days, from 1 to {MAX_LOG_DAYS}, or 'none'")
    return int(value)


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
        case "create-admin-key":
            key_id, secret = await admin_queries.create_admin_key(engine, args.name)
            print(
                f"key id: {key_id}\nkey:    {secret}\nStore the key now: it can't be shown again."
            )
        case "list-admin-keys":
            for k in await admin_queries.list_admin_keys(engine):
                status = f"revoked {k.revoked_at:%Y-%m-%d %H:%M}" if k.revoked_at else "active"
                used = f"{k.last_used_at:%Y-%m-%d %H:%M}" if k.last_used_at else "never"
                print(f"{k.id}  {k.prefix}…  {k.name:<16} last used {used}  {status}")
        case "revoke-admin-key":
            if not await admin_queries.revoke_admin_key(engine, args.key_id):
                print("error: no active admin key with that id", file=sys.stderr)
                return 1
            print("revoked: the admin API refuses it from now on")
        case "request-log":
            return await _request_log(engine, args)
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
        case "cache":
            return await _cache(engine, args)
        case "purge-cache":
            return await _purge(args)
        case "guardrails":
            return await _guardrails(engine, args)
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


async def _request_log(engine: AsyncEngine, args: argparse.Namespace) -> int:
    changes = {} if args.days is _UNCHANGED else {"log_days": args.days}
    settings = await admin_queries.app_settings(engine, args.app_id, changes)
    if settings is None:
        print(f"error: no app {args.app_id!r}", file=sys.stderr)
        return 1
    days = settings.log_days
    print(f"keeps requests for {days} days" if days else "keeps no requests")
    if changes:
        print(f"gateway processes apply the change within {get_settings().auth_cache_ttl_s:g} s")
        if days is None:
            print("the requests kept are deleted within the hour")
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


_CACHE_FLAGS = ("mode", "scope", "similarity", "ttl")


async def _cache(engine: AsyncEngine, args: argparse.Namespace) -> int:
    policies = await caching.list_policies(engine, args.app_id)
    changes = {f: v for f in _CACHE_FLAGS if (v := getattr(args, f)) is not _UNCHANGED}
    if args.feature is None:
        if changes or args.reset:
            print("error: name the feature to change", file=sys.stderr)
            return 1
        for feature, policy in policies.items():
            print(_describe_cache(feature, policy))
        print(f"other features: {_describe_cache('', DEFAULT_POLICY).strip()}")
        return 0
    if args.reset and changes:
        print("error: --reset takes no other changes", file=sys.stderr)
        return 1
    if args.reset:
        await caching.set_policy(engine, args.app_id, args.feature, None)
        policies.pop(args.feature, None)
    elif changes:
        old = policies.get(args.feature, DEFAULT_POLICY)
        try:
            policy = CachePolicy(
                _changed_value(args.mode, old.mode),
                _changed_value(args.scope, old.scope),
                _changed_value(args.similarity, old.similarity),
                _changed_value(args.ttl, old.ttl_s),
            )
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        await caching.set_policy(engine, args.app_id, args.feature, policy)
        policies[args.feature] = policy
    if args.reset or changes:
        print(f"gateway processes apply the change within {get_settings().auth_cache_ttl_s:g} s")
        print("entries already stored keep their TTL: purge-cache removes them now")
    print(_describe_cache(args.feature, policies.get(args.feature, DEFAULT_POLICY)))
    return 0


def _changed_value(new: Any, old: Any) -> Any:
    return old if new is _UNCHANGED else new


def _describe_cache(feature: str, policy: CachePolicy) -> str:
    text = f"{feature:<16} {policy.mode}"
    if policy.mode != "off":
        text += f", per {policy.scope}, ttl {policy.ttl_s} s"
    if policy.similarity is not None:
        text += f", similarity >= {policy.similarity:g}"
    return text


_GUARDRAIL_FLAGS = ("pii", "restore", "injection", "leaks", "format")


async def _guardrails(engine: AsyncEngine, args: argparse.Namespace) -> int:
    policies = await guarding.list_policies(engine, args.app_id)
    changes = {f: v for f in _GUARDRAIL_FLAGS if (v := getattr(args, f)) is not _UNCHANGED}
    changing = bool(changes or args.deny or args.no_deny)
    if args.feature is None:
        if changing or args.reset:
            print("error: name the feature to change", file=sys.stderr)
            return 1
        for feature, policy in policies.items():
            print(_describe_guardrails(feature, policy))
        print(f"other features: {_describe_guardrails('', DEFAULT_GUARDRAILS).strip()}")
        return 0
    if args.reset and changing:
        print("error: --reset takes no other changes", file=sys.stderr)
        return 1
    if args.reset:
        await guarding.set_policy(engine, args.app_id, args.feature, None)
        policies.pop(args.feature, None)
    elif changing:
        old = policies.get(args.feature, DEFAULT_GUARDRAILS)
        deny = () if args.no_deny else old.deny
        deny += tuple(p for p in dict.fromkeys(args.deny or ()) if p not in deny)
        try:
            policy = GuardrailPolicy(
                _changed_value(changes.get("pii", _UNCHANGED), old.pii),
                old.restore if "restore" not in changes else changes["restore"] == "on",
                _changed_value(changes.get("injection", _UNCHANGED), old.injection),
                deny,
                _changed_value(changes.get("leaks", _UNCHANGED), old.leaks),
                _changed_value(changes.get("format", _UNCHANGED), old.format),
            )
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        await guarding.set_policy(engine, args.app_id, args.feature, policy)
        policies[args.feature] = policy
    if args.reset or changing:
        print(f"gateway processes apply the change within {get_settings().auth_cache_ttl_s:g} s")
        if "leaks" in changes or "format" in changes:
            print("cached answers were checked as the old rule said: purge-cache removes them")
    print(_describe_guardrails(args.feature, policies.get(args.feature, DEFAULT_GUARDRAILS)))
    return 0


def _describe_guardrails(feature: str, policy: GuardrailPolicy) -> str:
    restore = ", restore" if policy.restore else ", no restore"
    text = f"{feature:<16} pii {policy.pii}{restore if policy.pii == 'mask' else ''}"
    text += f", injection {policy.injection}, leaks {policy.leaks}, format {policy.format}"
    if policy.deny:
        text += f", deny ({len(policy.deny)}/{MAX_DENY_PHRASES}): " + "; ".join(policy.deny)
    return text


async def _purge(args: argparse.Namespace) -> int:
    redis = Redis.from_url(get_settings().redis_url.get_secret_value())
    try:
        deleted = await CacheStore(redis, timeout_s=60).purge(args.app_id, args.feature)
    finally:
        await redis.aclose()
    print(f"deleted {deleted} cached answers")
    return 0
