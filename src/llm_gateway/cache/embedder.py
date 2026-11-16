"""The semantic cache's embedder: all-MiniLM-L6-v2, int8, on ONNX Runtime, in this process.

It runs on every exact miss of a semantic feature, so its time is added latency on a miss,
the case the 30 ms p95 target is for. Measured on the dev machine (a 15 W laptop CPU, one
thread per call), idle: 16 tokens 4.2 ms, 32 tokens 7.7 ms, 64 tokens 15 ms, 128 tokens 31 ms.
At 200 semantic misses a second it took 6.4 ms p50, 7.9 ms p95 for a 15-token question; the
fp32 model took 9.8 / 12.4 ms and moved no similarity on our test pairs by more than 0.015.
bge-small-en-v1.5 took twice as long as MiniLM at every length and separated paraphrases from
different questions no better. Ollama's nomic-embed-text over HTTP took 28 ms with curl, and
its one runner can't serve 200 embeddings a second.

The int8 file is the AVX2 build: every x86 server CPU since ~2015 has AVX2. ARM servers need
the repo's arm64 build, under another directory name (which names the cache's index).

So the cache embeds only the last user message, and only up to MAX_TOKENS. A longer message is
a task with content in it ("summarize this: ..."), where the content dominates the vector and
semantic matching would be both slow and wrong; such requests are matched exactly.

Inference runs in a thread pool (ONNX Runtime releases the GIL), one thread per call. When
`workers` calls are running and as many more are waiting, a new request skips the search
instead of queueing behind them: the cache never makes a miss slower than that.
"""

import asyncio
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

import httpx2
import numpy as np
import onnxruntime as ort
import structlog
from tokenizers import Tokenizer

log = structlog.get_logger()

MAX_TOKENS = 64  # including the [CLS] and [SEP] the tokenizer adds
_MAX_CHARS = 1024  # longer is surely over MAX_TOKENS: not worth tokenizing on the event loop

# Pinned to a revision and checked by hash, so a change upstream can't change our vectors
# (or ship us a different file).
MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = {  # local name -> (path in the repo, sha256)
    "model.onnx": (
        "onnx/model_quint8_avx2.onnx",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    ),
    "tokenizer.json": (
        "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
}


class Embedder:
    def __init__(self, directory: Path, *, workers: int) -> None:
        self.name = directory.name  # part of the cache's index and key names
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._tokenizer.no_truncation()  # we refuse long texts instead of cutting them
        self._tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.dim: int = self._session.get_outputs()[0].shape[-1]
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="embed")
        self._max_in_flight = 2 * workers
        self._in_flight = 0

    def tokens(self, text: str) -> list[int] | None:
        """The token ids to embed, or None if the text is longer than MAX_TOKENS."""
        if len(text) > _MAX_CHARS:
            return None
        ids = self._tokenizer.encode(text).ids
        return ids if len(ids) <= MAX_TOKENS else None

    async def embed(self, ids: list[int]) -> bytes | None:
        """The unit-length vector as float32 bytes, or None if the embedder is too busy.
        A caller that is cancelled leaves the call running; it still counts as in flight
        until it ends, so cancelled calls can't pile up unseen."""
        if self._in_flight >= self._max_in_flight:
            return None
        call = asyncio.get_running_loop().run_in_executor(self._pool, self._run, ids)
        self._in_flight += 1
        call.add_done_callback(self._ended)
        return await asyncio.shield(call)

    def embed_now(self, text: str) -> bytes:
        """Blocking, for startup and tests."""
        ids = self.tokens(text)
        if ids is None:
            raise ValueError("text too long to embed")
        return self._run(ids)

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    def _run(self, ids: list[int]) -> bytes:
        input_ids = np.array([ids], dtype=np.int64)
        feed = {
            "input_ids": input_ids,
            "attention_mask": np.ones_like(input_ids),
            "token_type_ids": np.zeros_like(input_ids),
        }
        outputs = cast(list[np.ndarray], self._session.run(None, feed))
        hidden = outputs[0][0]  # (tokens, dim)
        vector = hidden.mean(axis=0)  # the model's own pooling: the mean, then unit length
        vector /= np.linalg.norm(vector)
        return vector.astype(np.float32).tobytes()

    def _ended(self, call: asyncio.Future[bytes]) -> None:
        self._in_flight -= 1
        if not call.cancelled():
            call.exception()  # retrieved, so an abandoned failure isn't reported as unhandled


def load_embedder(directory: Path, *, workers: int) -> Embedder | None:
    """None, with a warning, if the model isn't there: semantic features then match exactly."""
    if not all((directory / name).is_file() for name in MODEL_FILES):
        log.warning(
            "cache.no_embedder", directory=str(directory), fix="gateway-admin fetch-embedder"
        )
        return None
    embedder = Embedder(directory, workers=workers)
    embedder.embed_now("warm up")  # the first call is several times slower
    return embedder


def fetch(directory: Path) -> None:
    """Downloads the pinned model files into `directory`, checking each one's sha256."""
    directory.mkdir(parents=True, exist_ok=True)
    timeout = httpx2.Timeout(30.0, read=120.0)
    with httpx2.Client(follow_redirects=True, timeout=timeout) as client:
        for name, (path, sha256) in MODEL_FILES.items():
            target = directory / name
            if target.is_file() and _sha256(target) == sha256:
                continue
            url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{path}"
            part = target.with_name(name + ".part")
            digest = hashlib.sha256()
            with client.stream("GET", url) as response, part.open("wb") as out:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    out.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != sha256:
                part.unlink()
                raise ValueError(f"{url}: sha256 {digest.hexdigest()}, expected {sha256}")
            part.replace(target)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()
