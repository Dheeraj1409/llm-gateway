"""Personal data in text: found, swapped for placeholders, and put back.

    EMAIL    name@example.co.in
    PHONE    Indian numbers: mobiles (98765 43210, +91-98765-43210, 09876543210, 91 98765 43210)
             and landlines with their area code (022 2345 6789, (080) 4123 4567, +91 80 4123
             4567). Other countries' only when written with a +: 8 to 15 digits
    AADHAAR  12 digits not starting with 0 or 1: grouped 4-4-4 (2345 6789 0123), or run
             together if the check digit is right (Verhoeff). Run-together 12-digit numbers are
             common (UPI and bank transaction references), and 1 in 10 of them passes the check
    PAN      5 letters, 4 digits, 1 letter (ABCDE1234F)

Regular expressions with checks, no model: microseconds per request, and what gets through is
predictable. Names, addresses, other ID numbers, digits other than 0-9, and anything spelled out
("nine eight seven ...", "ravi at gmail dot com") get through.

Each value becomes a numbered placeholder of its type ([EMAIL_1], [PHONE_2]). The model still
sees that an email was there, and writes the placeholder where the value belongs, which restore()
swaps back. The same value gets the same placeholder in every message of a request, numbered by
first appearance in the conversation, so earlier turns get the same placeholders on every turn.
A model can't reason about a value it doesn't see ("is this email valid?"): features that need
to turn masking off.
"""

import re
import string
from collections.abc import Mapping

TYPES = ("EMAIL", "PHONE", "AADHAAR", "PAN")

# Every pattern is ASCII-only, and no value can hold a quote or a backslash: a value put back
# into a JSON string (a tool call's arguments) leaves it valid JSON.
#
# Speed: one regex with all the patterns took 18 ms on a 40 KB prompt, because a pattern that
# starts with a lookbehind makes the engine try every branch at every character. So emails are
# found from their "@" (the domain, then the name walked back from it), and the patterns below
# only run on runs of digits (_DIGITS), which a simple pattern finds quickly: 0.3 ms on 40 KB.
_EMAIL_DOMAIN = re.compile(
    r"@[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*"
    r"\.[a-z]{2,24}(?![\w-])",
    re.ASCII | re.IGNORECASE,
)
_EMAIL_NAME = frozenset(string.ascii_letters + string.digits + "._%+-")
_ALNUM = frozenset(string.ascii_letters + string.digits)
_MAX_NAME = 64
# Four or more characters of digits and separators, from a digit, + or (, to a digit.
_DIGITS = re.compile(r"[0-9+(][0-9 ()+.-]{2,}[0-9]")
_SEPARATORS = str.maketrans("", "", " ()+.-")
_FEWEST_DIGITS = 10  # an Indian number or an Aadhaar; others' are written with a + and 8 or more
_FEWEST_DIGITS_WITH_PLUS = 8
_PAN = re.compile(r"(?<![a-z0-9])[a-z]{5}[0-9]{4}[a-z](?![a-z0-9])", re.ASCII | re.IGNORECASE)
_PAN_LETTERS = 5
_NUMBERS = re.compile(
    r"""
    # Not part of a longer group of digits, such as a 16-digit card number written 4-4-4-4.
    (?P<AADHAAR>
        (?<![0-9])(?<![0-9][ -])[2-9][0-9]{3}(?P<sep>[ -])[0-9]{4}(?P=sep)[0-9]{4}
        (?![ -]?[0-9])
    )
  | (?P<DIGITS>(?<![0-9])[0-9]{12}(?![0-9]))  # an Aadhaar, 91 and a mobile, or neither
  | (?P<PHONE>
        (?<![0-9+])
        (?:
            (?:(?:\+|00)91[ -]?|\(\+?91\)[ -]?)[1-9](?:[ -]?[0-9]){9}   # +91: 10 digits
          | (?:91[ -])?[6-9](?:[ -]?[0-9]){9}                           # mobile
          | 0[1-9](?:[ -]?[0-9]){9}                                     # 0 and 10 digits
          | \(0[1-9][0-9]\)\ ?[0-9](?:[ -]?[0-9]){7}                    # (022) 2345 6789
          | \(0[1-9][0-9]{2}\)\ ?[0-9](?:[ -]?[0-9]){6}                 # (0124) 412 3456
          | \(0[1-9][0-9]{3}\)\ ?[0-9](?:[ -]?[0-9]){5}                 # (01234) 41 2345
          | \+[1-9][0-9]{0,2}(?:[ .-]?(?:\([0-9]{1,4}\)|[0-9]{1,5})){1,6}  # other countries
        )
        (?![0-9])
    )
    """,
    re.VERBOSE | re.ASCII | re.IGNORECASE,
)
_PLACEHOLDER = re.compile(r"\[(?:EMAIL|PHONE|AADHAAR|PAN)_[0-9]{1,6}\]")

# Verhoeff's tables: multiplication in the dihedral group D5, and the position permutation.
_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_valid(digits: str) -> bool:
    """Whether the last digit is the Verhoeff check digit of the others (Aadhaar's checksum)."""
    check = 0
    for i, digit in enumerate(reversed(digits)):
        check = _D[check][_P[i % 8][ord(digit) - 48]]
    return check == 0


class Masker:
    """Masks the texts of one request, keeping what each placeholder stands for."""

    __slots__ = ("_by_value", "counts", "values")

    def __init__(self) -> None:
        self.values: dict[str, str] = {}  # placeholder -> the value it replaced, as first written
        self.counts: dict[str, int] = {}  # distinct values masked, by type in lower case
        self._by_value: dict[str, str] = {}  # value_key -> placeholder

    def mask(self, text: str) -> str:
        """The text with each value replaced; the same object if there was none."""
        found = find(text)
        if not found:
            return text
        pieces: list[str] = []
        last = 0
        for start, end, kind in found:
            pieces += (text[last:start], self._placeholder(kind, text[start:end]))
            last = end
        pieces.append(text[last:])
        return "".join(pieces)

    def _placeholder(self, kind: str, value: str) -> str:
        if (placeholder := self._by_value.get(key := value_key(kind, value))) is None:
            name = kind.lower()
            self.counts[name] = number = self.counts.get(name, 0) + 1
            placeholder = self._by_value[key] = f"[{kind}_{number}]"
            self.values[placeholder] = value
        return placeholder


def find(text: str) -> list[tuple[int, int, str]]:
    """Each value in the text as (start, end, type), in order."""
    emails = _emails(text) if "@" in text else []
    found = list(emails)
    for run in _DIGITS.finditer(text):
        chars = run.group()
        if len(chars) < _FEWEST_DIGITS_WITH_PLUS:
            start = run.start()
            if len(chars) == 4 and start >= _PAN_LETTERS and text[start - 1].isalpha():
                if pan := _PAN.match(text, start - _PAN_LETTERS):
                    found.append((pan.start(), pan.end(), "PAN"))
            continue
        digits = len(chars.translate(_SEPARATORS))
        if digits < (_FEWEST_DIGITS_WITH_PLUS if "+" in chars else _FEWEST_DIGITS):
            continue
        for match in _NUMBERS.finditer(text, *run.span()):
            kind = _kind(match.lastgroup, match.group())
            if kind is not None and not _inside(match.span(), emails):
                found.append((*match.span(), kind))
    if emails and len(found) > len(emails):
        found.sort()
    return found


def _emails(text: str) -> list[tuple[int, int, str]]:
    """From each "@" followed by a domain, the name before it: up to 64 characters, starting with
    a letter or digit, after a character that can't be part of a name."""
    found: list[tuple[int, int, str]] = []
    for domain in _EMAIL_DOMAIN.finditer(text):
        at = domain.start()
        start = at
        while start > 0 and at - start < _MAX_NAME and text[start - 1] in _EMAIL_NAME:
            start -= 1
        if start > 0 and text[start - 1] in _EMAIL_NAME:
            continue  # a longer name than an email can have
        while start < at and text[start] not in _ALNUM:
            start += 1
        if start < at and (not found or start >= found[-1][1]):
            found.append((start, domain.end(), "EMAIL"))
    return found


def _inside(span: tuple[int, int], emails: list[tuple[int, int, str]]) -> bool:
    return any(start < span[1] and span[0] < end for start, end, _ in emails)


def _kind(group: str | None, value: str) -> str | None:
    match group:
        case "DIGITS":
            if value[0] in "23456789" and verhoeff_valid(value):
                return "AADHAAR"
            return "PHONE" if value.startswith("91") and value[2] in "6789" else None
        case "PHONE":
            # Indian numbers always have 10-14 digits; this bounds the other countries'
            return "PHONE" if 8 <= sum(c.isdigit() for c in value) <= 15 else None
        case _:
            return group


def value_key(kind: str, value: str) -> str:
    """The same for every way of writing one value, e.g. +91 98765-43210 and 09876543210."""
    return f"{kind}:{_canonical(kind, value)}"


def _canonical(kind: str, value: str) -> str:
    """One spelling per value: +91 98765-43210 and 09876543210 are the same phone."""
    match kind:
        case "EMAIL":
            return value.lower()
        case "PAN":
            return value.upper()
        case "PHONE":
            digits = "".join(c for c in value if c.isdigit()).removeprefix("00")
            if len(digits) == 12 and digits.startswith("91"):
                return digits[2:]
            return digits[1:] if len(digits) == 11 and digits[0] == "0" else digits
        case _:
            return "".join(c for c in value if c.isdigit())


def restore(text: str, values: Mapping[str, str]) -> str:
    """The text with each placeholder of `values` swapped back. Others (one the model made up,
    or one the user typed) stay as they are."""
    if "[" not in text:
        return text
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(), m.group()), text)


class StreamRestorer:
    """restore() for text that arrives in pieces: a placeholder can be split between two
    chunks ("[PHO", "NE_1]"), so a piece that ends in what could be the start of one is held
    back until the next piece shows whether it is. That delays at most 14 characters."""

    __slots__ = ("_held", "_values")

    def __init__(self, values: Mapping[str, str]) -> None:
        self._values = values
        self._held = ""

    def feed(self, piece: str) -> str:
        text = self._held + piece
        cut = text.rfind("[")
        if cut != -1 and _could_be_placeholder(text[cut:]):
            self._held, text = text[cut:], text[:cut]
        else:
            self._held = ""
        return restore(text, self._values)

    def flush(self) -> str:
        """What is held back, at the end of the text: the start of a placeholder never finished."""
        held, self._held = self._held, ""
        return held


def _could_be_placeholder(tail: str) -> bool:
    """Whether `tail`, which starts with "[", is the start of a placeholder."""
    name, underscore, number = tail[1:].partition("_")
    if not underscore:
        return any(t.startswith(name) for t in TYPES)
    return (
        name in TYPES and len(number) <= 6 and number.isascii() and (number.isdigit() or not number)
    )
