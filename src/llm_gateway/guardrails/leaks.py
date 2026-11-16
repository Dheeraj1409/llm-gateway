"""Personal data in a model's answer that its request didn't hold: a leak.

The request's values are masked before the model sees them (guardrails/pii.py), so a value found
in the answer as the model wrote it came from the model: remembered from its training data, or
made up. For a feature that doesn't mask, the values its request held (`known`, by
pii.value_key) are not leaks.

The detector is the input's (pii.find), except for email addresses at domains reserved for
examples (example.com, .test, ...: RFC 2606), which models write in code samples and which
belong to no one.

StreamScanner checks a streamed answer as it goes, and never sends part of a value: it holds
back the end of the text while that could still grow into one. That is the last word, which
could be the start of an email whose "@" hasn't arrived, and a trailing run of digits and
separators, which could be half a phone number. So the client gets each word one chunk late:
about one token, plus the rest of a number while it's being written.
"""

import re
import string

from llm_gateway.guardrails import pii

Found = list[tuple[int, int, str]]  # (start, end, type), as pii.find returns them

_RESERVED = (
    ".example.com",
    ".example.net",
    ".example.org",
    ".example",
    ".test",
    ".invalid",
    ".localhost",
)

# What the end of a streamed text can hold back. A word: the characters of an email address.
# A number: digits and the separators phone numbers are written with, starting at a digit, "+"
# or "(". Each is capped at the longest value it can be part of (an email's 64-character name
# and its domain; a 15-digit international number written with separators); past that, the
# start of the run goes out, unless a value found there continues past the cut.
_WORD = string.ascii_letters + string.digits + "._%+-@"
_ALNUM = frozenset(string.ascii_letters + string.digits)
_MAX_WORD = 320
_NUMBER = string.digits + " ()+.-"
_NUMBER_START = frozenset(string.digits + "+(")
_MAX_NUMBER = 48
_TRIGGER = re.compile(r"[0-9@]")  # every value holds one: emails an "@", the others digits


def find(text: str, known: frozenset[str] = frozenset()) -> Found:
    return [f for f in pii.find(text) if not _ignored(text, f, known)]


def _ignored(text: str, found: tuple[int, int, str], known: frozenset[str]) -> bool:
    start, end, kind = found
    value = text[start:end]
    if kind == "EMAIL" and ("." + value.rpartition("@")[2].lower()).endswith(_RESERVED):
        return True
    return bool(known) and pii.value_key(kind, value) in known


def redact(text: str, found: Found) -> str:
    """Each value found becomes [PHONE_REDACTED] and the like. That isn't a placeholder, so
    restoring leaves it alone, and it holds no quote: JSON tool arguments stay valid."""
    pieces: list[str] = []
    last = 0
    for start, end, kind in found:
        pieces += (text[last:start], f"[{kind}_REDACTED]")
        last = end
    pieces.append(text[last:])
    return "".join(pieces)


class Tally:
    """Leaks found, as distinct values by type in lower case (like the input's counts), into
    `counts`. One tally can take every text of an answer."""

    __slots__ = ("_seen", "counts")

    def __init__(self, counts: dict[str, int]) -> None:
        self.counts = counts
        self._seen: set[str] = set()

    def add(self, text: str, found: Found) -> None:
        for start, end, kind in found:
            key = pii.value_key(kind, text[start:end])
            if key not in self._seen:
                self._seen.add(key)
                name = kind.lower()
                self.counts[name] = self.counts.get(name, 0) + 1


class StreamScanner:
    """find() for text that arrives in pieces, which redacts each leak or, with `block`, stops at
    the first: the text before it goes out, nothing after it does."""

    __slots__ = ("_block", "_held", "_known", "_tally", "blocked")

    def __init__(self, known: frozenset[str], tally: Tally, *, block: bool) -> None:
        self._known = known
        self._tally = tally
        self._block = block
        self._held = ""
        self.blocked = False

    def feed(self, piece: str) -> str:
        """What can go out now."""
        if self.blocked:
            return ""
        text = self._held + piece
        cut = _cut(text)
        if _TRIGGER.search(text) is None:  # most chunks of prose: nothing to look for
            self._held = text[cut:]
            return text[:cut]
        found = find(text, self._known)
        final: Found = []
        for start, end, kind in found:
            if start >= cut:
                break
            if end > cut:  # a value the cut would split: it waits, whole
                cut = start
                break
            final.append((start, end, kind))
        self._held = text[cut:]
        return self._out(text[:cut], final)

    def flush(self) -> str:
        """What is held back, at the end of the text."""
        text, self._held = self._held, ""
        if self.blocked or not text:
            return ""
        return self._out(text, find(text, self._known))

    def _out(self, text: str, found: Found) -> str:
        if not found:
            return text
        self._tally.add(text, found)
        if not self._block:
            return redact(text, found)
        self.blocked, self._held = True, ""
        return text[: found[0][0]]


def _cut(text: str) -> int:
    """Where the part that could still grow into a value starts."""
    end = len(text)
    word = max(len(text.rstrip(_WORD)), end - _MAX_WORD)
    while word < end and text[word] not in _ALNUM:  # no value starts with ".", "+", "@", ...
        word += 1
    number = max(len(text.rstrip(_NUMBER)), end - _MAX_NUMBER)
    while number < end and text[number] not in _NUMBER_START:
        number += 1
    return min(word, number)
