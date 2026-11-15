"""gateway-admin: manage apps and keys until the admin page exists (Topic 15).

    gateway-admin create-app blog-writer
    gateway-admin create-key blog-writer --name prod
    gateway-admin list-keys [blog-writer]
    gateway-admin revoke-key <key-id>
    gateway-admin limits blog-writer [--rpm 600] [--tpm 200000] [--user-rpm 60] [--user-tpm none]

`limits` shows the app's rate limits and changes the ones given; "none" removes a limit.

Rotating a key without downtime: create a second key, deploy the app with it, wait until
list-keys shows the old key's last use stop moving, then revoke the old key.
"""

import argparse
import asyncio
import sys
from dataclasses import asdict
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from llm_gateway.auth import queries
from llm_gateway.config import get_settings
from llm_gateway.db import make_engine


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
    return parser


_LIMIT_FLAGS = ("rpm", "tpm", "user_rpm", "user_tpm")
_UNCHANGED = object()


def _limit(value: str) -> int | None:
    if value == "none":
        return None
    if not value.isdigit() or int(value) == 0:
        raise argparse.ArgumentTypeError("a positive integer or 'none'")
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
        case _:
            raise AssertionError(args.command)
    return 0
