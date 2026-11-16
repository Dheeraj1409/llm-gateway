"""Open-loop load generator: requests go out on schedule whatever the responses do, and latency
counts from the scheduled time, so a slow server can't hide its queue (no coordinated omission).

    python loadtest/load.py --port 8000 --key-file loadtest/key.txt --rate 200 --seconds 60 \
        [--stream 0.5] [--model standard] [--kill PID --kill-at 20] [--out results.jsonl]
    python loadtest/load.py --port 8000 --traffic traffic.jsonl --speed 10 \
        --key-file loadtest/keys.txt                                        # replay

Synthetic requests ask a new question each time (all cache misses) at temperature 0, so the
exact cache looks up and stores on every one. A traffic file (traffic.py) holds one {"t":
seconds, "app": ..., "body": {...}} per line; the key file then has an "<app> <key>" line per
app. Raw sockets and one write per request: httpx2 clients stall ~40 ms per POST
(notes/tcp-stall.md), which would cap the generator, not the gateway.
"""

import argparse
import asyncio
import json
import os
import random
import re
import signal
import time
from collections import Counter
from dataclasses import asdict, dataclass

MODEL_RE = re.compile(rb'"model": ?"([^"]+)"')
TAG_RE = re.compile(rb"\[q:([0-9a-f]{10})\]")  # the stub names the question it answered


@dataclass(slots=True)
class Result:
    t: float  # scheduled send time, seconds from the start
    status: int  # 0 = connection failed
    ok: bool  # 200 and, for a stream, it ended with [DONE] and no error event
    latency_ms: float  # scheduled time to the last byte
    ttfb_ms: float | None  # scheduled time to the first content token (streams)
    stream: bool
    model: str
    cache: str
    feature: str = ""
    tag: str = ""  # the question the answer was written for (stub tag), to check cache hits


def synthetic(args: argparse.Namespace) -> list[tuple[float, str, dict]]:
    run = random.randrange(10**9)
    n = int(args.rate * args.seconds)
    return [
        (
            i / args.rate,
            "",
            {
                "model": args.model,
                "messages": [
                    {"role": "user", "content": f"Run {run} question {i}: why is my order late?"}
                ],
                "temperature": 0,
                "stream": random.random() < args.stream,
                "gateway": {"user_id": f"user-{i % 200}"},
            },
        )
        for i in range(n)
    ]


def replay(path: str, speed: float) -> list[tuple[float, str, dict]]:
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    start = rows[0]["t"]
    return [((row["t"] - start) / speed, row["app"], row["body"]) for row in rows]


def keys(path: str) -> dict[str, str]:
    """{app: key} from "<app> <key>" lines; a bare key is the key for every app ("")."""
    found = {}
    with open(path) as f:
        for line in f:
            if m := re.fullmatch(r"\s*([a-z0-9-]+)\s+(gwk_\S+)\s*", line):
                found[m.group(1)] = m.group(2)
            elif m := re.search(r"gwk_\S+", line):
                found[""] = m.group(0)
    return found


def payload(body: dict, key: str) -> bytes:
    data = json.dumps(body).encode()
    return (
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: gw\r\nAuthorization: Bearer %s\r\n"
        b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
        % (key.encode(), len(data), data)
    )


async def read_response(
    r: asyncio.StreamReader, t0: float
) -> tuple[int, bytes, dict, float | None]:
    status = int((await r.readline()).split()[1])
    headers = {}
    while (line := await r.readline()) != b"\r\n":
        name, _, value = line.partition(b":")
        headers[name.strip().lower()] = value.strip()
    if b"content-length" in headers:
        return status, await r.readexactly(int(headers[b"content-length"])), headers, None
    parts, first = [], None
    while size := int((await r.readline()).strip(), 16):
        part = (await r.readexactly(size + 2))[:-2]
        if (
            first is None
            and b'"content":"' in part.replace(b" ", b"")
            and b'"content":""' not in part.replace(b" ", b"")
        ):
            first = time.perf_counter() - t0
        parts.append(part)
    await r.readline()
    return status, b"".join(parts), headers, first


class Pool:
    """Idle keep-alive connections; a new one is opened whenever none is free. Connections idle
    for 4 s are dropped: uvicorn closes them at 5 s, and a request sent on one would fail."""

    def __init__(self, port: int) -> None:
        self.port, self.idle = port, []

    async def get(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        while self.idle:
            r, w, used = self.idle.pop()
            if time.perf_counter() - used < 4.0:
                return r, w
            w.close()
        return await asyncio.open_connection("127.0.0.1", self.port)

    def put(self, conn: tuple[asyncio.StreamReader, asyncio.StreamWriter]) -> None:
        self.idle.append((*conn, time.perf_counter()))


async def one(pool: Pool, start: float, at: float, body: dict, key: str) -> Result:
    await asyncio.sleep(max(0.0, start + at - time.perf_counter()))
    t0 = start + at
    stream = bool(body.get("stream"))
    feature = body.get("gateway", {}).get("feature", "")
    try:
        conn = await pool.get()
        conn[1].write(payload(body, key))
        status, data, headers, first = await read_response(conn[0], t0)
        pool.put(conn)
    except (OSError, asyncio.IncompleteReadError, ValueError, IndexError):
        return Result(
            at, 0, False, (time.perf_counter() - t0) * 1000, None, stream, "", "", feature
        )
    ok = status == 200 and (not stream or (b"data: [DONE]" in data and b'"error"' not in data))
    model = m.group(1).decode() if (m := MODEL_RE.search(data)) else ""
    return Result(
        at,
        status,
        ok,
        (time.perf_counter() - t0) * 1000,
        None if first is None else first * 1000,
        stream,
        model,
        headers.get(b"x-gateway-cache", b"").decode(),
        feature,
        m.group(1).decode() if (m := TAG_RE.search(data)) else "",
    )


def pct(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))] if values else float("nan")


def report(results: list[Result], took: float) -> None:
    ok = [x for x in results if x.ok]
    sent = len(results) / max(x.t for x in results)
    print(
        f"{len(results)} requests sent at {sent:.0f} req/s, done in {took:.1f} s, "
        f"ok {len(ok)} ({100 * len(ok) / len(results):.3f}%)"
    )
    print(
        "status:",
        dict(Counter(x.status for x in results)),
        " models:",
        dict(Counter(x.model for x in ok)),
    )
    for name, rows in (
        ("non-stream", [x for x in ok if not x.stream]),
        ("stream", [x for x in ok if x.stream]),
    ):
        if rows:
            lat = [x.latency_ms for x in rows]
            line = (
                f"{name:10} n={len(rows):6}  latency p50 {pct(lat, 0.5):7.1f}"
                f"  p95 {pct(lat, 0.95):7.1f}  p99 {pct(lat, 0.99):7.1f} ms"
            )
            if ttfb := [x.ttfb_ms for x in rows if x.ttfb_ms is not None]:
                line += f"  | first token p50 {pct(ttfb, 0.5):6.1f}  p95 {pct(ttfb, 0.95):6.1f} ms"
            print(line)
    failed = Counter(int(x.t) for x in results if not x.ok)
    if failed:
        print("failures by second sent:", dict(sorted(failed.items())))


async def run(
    plan: list[tuple[float, str, dict]], args: argparse.Namespace, by_app: dict[str, str]
) -> list[Result]:
    pool = Pool(args.port)
    start = time.perf_counter() + 0.5
    if args.kill:
        loop = asyncio.get_running_loop()
        loop.call_at(loop.time() + 0.5 + args.kill_at, os.kill, args.kill, signal.SIGKILL)
    results = await asyncio.gather(
        *(one(pool, start, at, body, by_app.get(app) or by_app[""]) for at, app, body in plan)
    )
    report(results, time.perf_counter() - start)
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--key-file", default="loadtest/key.txt")
    p.add_argument("--rate", type=float, default=200)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--stream", type=float, default=0.5, help="share of requests streamed")
    p.add_argument("--model", default="standard")
    p.add_argument("--traffic", help="replay this file instead of synthetic requests")
    p.add_argument("--speed", type=float, default=10.0)
    p.add_argument("--kill", type=int, help="pid to SIGKILL at --kill-at seconds")
    p.add_argument("--kill-at", type=float, default=20.0)
    p.add_argument("--out", help="write every result here as JSON lines")
    args = p.parse_args()
    plan = replay(args.traffic, args.speed) if args.traffic else synthetic(args)
    results = asyncio.run(run(plan, args, keys(args.key_file)))
    if args.out:
        with open(args.out, "w") as f:
            f.writelines(json.dumps(asdict(x)) + "\n" for x in results)


if __name__ == "__main__":
    main()
