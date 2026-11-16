"""Leaks in an answer: values the request didn't hold, found whole and as they stream."""

import random

import pytest

from llm_gateway.guardrails import leaks, pii
from llm_gateway.guardrails.leaks import StreamScanner, Tally

PHONE = "+91 98765 43210"


def kinds(text: str, known: frozenset[str] = frozenset()) -> list[str]:
    return [kind for _, _, kind in leaks.find(text, known)]


# ---------------------------------------------------------------- whole texts


def test_every_value_type_is_a_leak() -> None:
    text = f"Call {PHONE}, mail ravi@gmail.com, Aadhaar 2345 6789 0123, PAN ABCDE1234F."
    assert kinds(text) == ["PHONE", "EMAIL", "AADHAAR", "PAN"]


@pytest.mark.parametrize(
    "email",
    [
        "user@example.com",
        "a.b@mail.example.org",
        "dev@example.net",
        "x@shop.test",
        "y@host.example",
        "z@nowhere.invalid",
        "root@db.localhost",
    ],
)
def test_addresses_at_example_domains_are_not_leaks(email: str) -> None:
    assert kinds(f"write to {email} for help") == []


@pytest.mark.parametrize("email", ["a@notexample.com", "b@example.co.in", "c@testing.io"])
def test_domains_that_only_look_reserved_are_leaks(email: str) -> None:
    assert kinds(f"write to {email}") == ["EMAIL"]


def test_the_requests_own_values_are_not_leaks_however_written() -> None:
    known = frozenset({pii.value_key("PHONE", "09876543210")})
    assert kinds(f"I'll call {PHONE} and 98765-43210", known) == []
    assert kinds("I'll call 91234 56789", known) == ["PHONE"]


def test_redacting_keeps_the_text_around_and_json_valid() -> None:
    text = '{"to": "ravi@gmail.com", "note": "call +91 98765 43210 now"}'
    redacted = leaks.redact(text, leaks.find(text))
    assert redacted == '{"to": "[EMAIL_REDACTED]", "note": "call [PHONE_REDACTED] now"}'
    assert pii.restore(redacted, {"[EMAIL_1]": "x@y.com"}) == redacted  # not a placeholder


def test_a_tally_counts_distinct_values_by_type() -> None:
    counts: dict[str, int] = {}
    tally = Tally(counts)
    text = f"{PHONE}, 09876543210, 91234 56789"
    tally.add(text, leaks.find(text))
    tally.add("again 98765 43210", leaks.find("again 98765 43210"))
    assert counts == {"phone": 2}


# ---------------------------------------------------------------- streams

CORPUS = [
    "Hello there, how can I help you today?",
    f"Sure! Call {PHONE} or mail ravi.kumar@gmail.com today.",
    "Aadhaar 2345 6789 0123 and card 4111 2345 6789 0123 4567 differ.",
    "Numbers: 2024-11-16 12:30, order #98231, total 1,250.00",
    "PAN abcde1234f in lower case, and ABCDE1234F, and XABCDE1234FX (not one).",
    "See user@example.com in the docs; write to help@zomato.com instead.",
    "मेरा नंबर 98765 43210 है, और ईमेल ravi@gmail.com",
    "Run-together 234567890124 passes Verhoeff; 919876543210 is a mobile.",
    '{"name": "Ravi", "phone": "(022) 2345 6789", "email": "r@x.co"}',
    "a" * 400 + "@gmail.com ends a long word",
    "x" * 30 + "ravi@gmail.com" + "y" * 300,
    "1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 98765 43210",
    "Ends with a number +44 20 7946 0958",
    "Ends mid-email ravi@gm",
    "Dots and dashes .-.-. (+) ...",
]


def redacted(text: str) -> str:
    return leaks.redact(text, leaks.find(text))


def stream(pieces: list[str], *, block: bool = False) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    scanner = StreamScanner(frozenset(), Tally(counts), block=block)
    out = "".join(scanner.feed(piece) for piece in pieces) + scanner.flush()
    return out, counts


def splits(text: str, rng: random.Random) -> list[str]:
    cuts = sorted(rng.sample(range(1, len(text)), k=min(len(text) - 1, rng.randint(1, 12))))
    return [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True)]


@pytest.mark.parametrize("text", CORPUS)
def test_a_streamed_text_is_redacted_as_the_whole_text_is(text: str) -> None:
    rng = random.Random(text)
    expected = redacted(text)
    assert stream(list(text))[0] == expected  # a character at a time
    for _ in range(200):
        assert stream(splits(text, rng))[0] == expected


@pytest.mark.parametrize("text", CORPUS)
def test_a_blocked_stream_sends_exactly_the_text_before_the_first_leak(text: str) -> None:
    found = leaks.find(text)
    expected = text if not found else text[: found[0][0]]
    rng = random.Random(text)
    for _ in range(100):
        assert stream(splits(text, rng), block=True)[0] == expected


def test_a_value_never_goes_out_in_part() -> None:
    counts: dict[str, int] = {}
    scanner = StreamScanner(frozenset(), Tally(counts), block=False)
    sent = [scanner.feed(piece) for piece in ["Call +91 98", "765 4", "3210", " now", "."]]
    assert sent == ["Call ", "", "", "[PHONE_REDACTED] ", ""]
    assert scanner.flush() == "now."
    assert counts == {"phone": 1}


def test_prose_is_held_back_one_word() -> None:
    scanner = StreamScanner(frozenset(), Tally({}), block=False)
    sent = [scanner.feed(piece) for piece in ["Hello", " there", ",", " how", " are", " you"]]
    assert sent == ["", "Hello ", "there,", " ", "how ", "are "]
    assert scanner.flush() == "you"


def test_text_without_word_characters_is_not_held() -> None:
    scanner = StreamScanner(frozenset(), Tally({}), block=False)
    assert scanner.feed("नमस्ते दुनिया ") == "नमस्ते दुनिया "


def test_a_blocked_scanner_sends_nothing_more() -> None:
    counts: dict[str, int] = {}
    scanner = StreamScanner(frozenset(), Tally(counts), block=True)
    assert scanner.feed("Mail ravi@gmail.com") == "Mail "
    assert scanner.feed(" now") == ""
    assert scanner.blocked and scanner.flush() == "" and counts == {"email": 1}


def test_held_text_is_bounded() -> None:
    scanner = StreamScanner(frozenset(), Tally({}), block=False)
    assert len(scanner.feed("z" * 1000)) == 1000 - 320  # a word longer than any email
    scanner.flush()
    assert len(scanner.feed("1 " * 100)) >= 200 - 48  # digits longer than any number
    assert len(scanner.flush()) <= 48
