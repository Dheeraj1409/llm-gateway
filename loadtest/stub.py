"""Fake OpenAI-compatible upstream for load and fault tests.

    python loadtest/stub.py --port 9001 [--ttft-ms 250] [--token-ms 25] [--tokens 30]
                            [--error-rate 0] [--drop-rate 0]

Answers POST /v1/chat/completions, streamed or not, after a set delay: the first token after
--ttft-ms, then one token every --token-ms. --error-rate answers that share of calls with a 500;
--drop-rate cuts that share of streams after their first token. Kill the process to take the
provider down. Plain asyncio, so it costs little CPU next to the gateway on one machine.
"""

import argparse
import asyncio
import json
import random
import time

TOKEN = "lorem "  # one word per token


def chunk(model: str, delta: dict[str, str], finish: str | None = None) -> bytes:
    data = {
        "id": "stub",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return sse(data)


def sse(data: object) -> bytes:
    event = f"data: {json.dumps(data)}\n\n".encode()
    return b"%x\r\n%s\r\n" % (len(event), event)  # one HTTP chunk per event


def usage(prompt: str, tokens: int) -> dict[str, int]:
    prompt_tokens = len(prompt) // 4 + 1
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": tokens,
        "total_tokens": prompt_tokens + tokens,
    }


async def stream(
    w: asyncio.StreamWriter, model: str, prompt: str, args: argparse.Namespace
) -> bool:
    w.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
    )
    await asyncio.sleep(args.ttft_ms / 1000)  # providers send the role chunk with the first token
    w.write(chunk(model, {"role": "assistant", "content": ""}))
    for i in range(args.tokens):
        if i:
            await asyncio.sleep(args.token_ms / 1000)
        w.write(chunk(model, {"content": TOKEN}))
        if i == 0 and random.random() < args.drop_rate:
            return False  # cut mid-stream: the caller closes the connection
    w.write(chunk(model, {}, "stop"))
    w.write(
        sse(
            {
                "id": "stub",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [],
                "usage": usage(prompt, args.tokens),
            }
        )
    )
    event = b"data: [DONE]\n\n"
    w.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(event), event))
    return True


async def complete(
    w: asyncio.StreamWriter, model: str, prompt: str, args: argparse.Namespace
) -> None:
    await asyncio.sleep((args.ttft_ms + args.token_ms * (args.tokens - 1)) / 1000)
    body = json.dumps(
        {
            "id": "stub",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": TOKEN * args.tokens},
                }
            ],
            "usage": usage(prompt, args.tokens),
        }
    ).encode()
    w.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
        b"Content-Length: %d\r\n\r\n%s" % (len(body), body)
    )


def error(w: asyncio.StreamWriter, status: bytes, message: str) -> None:
    body = json.dumps({"error": {"message": message, "type": "server_error"}}).encode()
    w.write(
        b"HTTP/1.1 %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
        % (status, len(body), body)
    )


async def handle(
    r: asyncio.StreamReader, w: asyncio.StreamWriter, args: argparse.Namespace
) -> None:
    try:
        while head := await r.readuntil(b"\r\n\r\n"):
            length = 0
            for line in head.split(b"\r\n"):
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":")[1])
            req = json.loads(await r.readexactly(length)) if length else {}
            if not head.startswith(b"POST /v1/chat/completions "):
                error(w, b"404 Not Found", "not found")
            elif random.random() < args.error_rate:
                error(w, b"500 Internal Server Error", "injected fault")
            else:
                model = req.get("model", "stub")
                prompt = json.dumps(req.get("messages", []))
                if req.get("stream"):
                    if not await stream(w, model, prompt, args):
                        break
                else:
                    await complete(w, model, prompt, args)
            await w.drain()
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    finally:
        w.close()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--ttft-ms", type=float, default=250)
    parser.add_argument("--token-ms", type=float, default=25)
    parser.add_argument("--tokens", type=int, default=30)
    parser.add_argument("--error-rate", type=float, default=0.0)
    parser.add_argument("--drop-rate", type=float, default=0.0)
    args = parser.parse_args()
    server = await asyncio.start_server(
        lambda r, w: handle(r, w, args), "127.0.0.1", args.port, backlog=4096
    )
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
