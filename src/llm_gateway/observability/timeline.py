"""When each step of one request ran. The hot path only reads the clock: the log line, the
metrics and the trace spans are all built from the timeline after the response has been sent.
So the pipeline never touches OpenTelemetry, and a span can't outlive the task that opened it
(which is what breaks OTel's context handling in async generators)."""

import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

LLM_STEP = "llm"  # waiting on the model provider: one step per attempt
RETRY_WAIT_STEP = "retry_wait"  # the back-off before retrying a failed attempt
READ_BODY_STEP = "read_body"  # waiting on the client to send the request body
_WAITING = (LLM_STEP, RETRY_WAIT_STEP, READ_BODY_STEP)  # the time that isn't gateway overhead


@dataclass(frozen=True, slots=True)
class Step:
    name: str
    start: int  # perf_counter_ns()
    end: int
    error: str | None = None
    provider: str | None = None  # LLM steps: the model this attempt called
    model: str | None = None


class Timeline:
    __slots__ = ("end", "first_token", "start", "steps", "wall_start")

    def __init__(self) -> None:
        self.start = time.perf_counter_ns()
        self.wall_start = time.time_ns()  # the same instant on the wall clock, for span times
        self.steps: list[Step] = []
        # Streams: when the first text (content or tool call arguments) went out. Not the first
        # byte: a stream can start with a chunk that holds none (the role; or the first word,
        # held back by the output guardrails), and the time to first word is what users see.
        self.first_token: int | None = None
        self.end = 0  # set by close()

    now = staticmethod(time.perf_counter_ns)

    def add(
        self,
        name: str,
        start: int,
        *,
        error: str | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> None:
        """Records a step that started at `start` and ends now."""
        self.steps.append(Step(name, start, time.perf_counter_ns(), error, provider, model))

    @contextmanager
    def step(self, name: str) -> Generator[None]:
        start = time.perf_counter_ns()
        error = None
        try:
            yield
        except BaseException as e:
            error = type(e).__name__
            raise
        finally:
            self.add(name, start, error=error)

    def close(self) -> None:
        self.end = time.perf_counter_ns()

    def wall(self, t: int) -> int:
        """A perf_counter_ns() reading as Unix-epoch nanoseconds."""
        return self.wall_start + (t - self.start)

    def duration_ns(self) -> int:
        return self.end - self.start

    def step_ns(self, name: str) -> int:
        return sum(s.end - s.start for s in self.steps if s.name == name)

    def overhead_ns(self) -> int:
        """Added latency: everything but waiting on the client's body and on the provider.

        The back-off between attempts counts as waiting on the provider: it's the price of a
        failure upstream, not of the gateway's own work. The body is excluded because a slow
        sender isn't gateway time: a client whose TCP stack holds back the body (Nagle against
        delayed ACKs) stalls a request ~40 ms.
        For a stream, relaying each chunk overlaps with the model generating the next one, so
        it adds nothing to the total. It counts as upstream time here, and the overhead is the
        time before the first upstream call plus the time after the last one."""
        return self.duration_ns() - sum(self.step_ns(name) for name in _WAITING)

    def llm_steps(self) -> list[Step]:
        return [s for s in self.steps if s.name == LLM_STEP]

    def ttft_ns(self) -> int | None:
        return None if self.first_token is None else self.first_token - self.start


def ms(ns: int) -> float:
    return round(ns / 1e6, 2)
