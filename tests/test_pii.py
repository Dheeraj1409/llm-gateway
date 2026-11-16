"""PII masking: what is found, what is left alone, placeholders, restoring, and the seeded test
set the spec measures masking accuracy on (200 messages, >= 99%)."""

import json
import random
import string

import pytest

from llm_gateway.guardrails import pii
from llm_gateway.guardrails.pii import Masker, StreamRestorer


def check_digit(digits: str) -> str:
    """`digits` with the Verhoeff check digit appended."""
    return next(digits + d for d in string.digits if pii.verhoeff_valid(digits + d))


AADHAAR = check_digit("23456789012")  # 234567890124

# ---------------------------------------------------------------- what is found


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        ("ravi.kumar@gmail.com", "EMAIL"),
        ("Ravi.Kumar+orders@mail.example.co.in", "EMAIL"),
        ("r_k-99@x.io", "EMAIL"),
        ("9876543210@gmail.com", "EMAIL"),  # one email, not a phone inside one
        ("9876543210", "PHONE"),
        ("98765 43210", "PHONE"),
        ("98765-43210", "PHONE"),
        ("987 654 3210", "PHONE"),
        ("+91 98765 43210", "PHONE"),
        ("+91-98765-43210", "PHONE"),
        ("+919876543210", "PHONE"),
        ("(+91) 98765-43210", "PHONE"),
        ("0091 9876543210", "PHONE"),
        ("91 98765 43210", "PHONE"),
        ("919876543210", "PHONE"),  # 91 and a mobile, run together
        ("09876543210", "PHONE"),
        ("022 2345 6789", "PHONE"),
        ("080-41234567", "PHONE"),
        ("(022) 2345 6789", "PHONE"),
        ("(0124) 412 3456", "PHONE"),
        ("+91 80 4123 4567", "PHONE"),
        ("+44 20 7946 0958", "PHONE"),
        ("+1 (415) 555-2671", "PHONE"),
        ("+65 9123 4567", "PHONE"),
        ("2345 6789 0123", "AADHAAR"),  # grouped: an Aadhaar whatever its check digit
        ("2345-6789-0123", "AADHAAR"),
        (AADHAAR, "AADHAAR"),  # run together: only with the right check digit
        ("ABCDE1234F", "PAN"),
        ("abcde1234f", "PAN"),
    ],
)
def test_each_kind_of_value_is_found_in_its_usual_spellings(value: str, kind: str) -> None:
    text = f"details: {value}."
    assert pii.find(text) == [(9, 9 + len(value), kind)]


@pytest.mark.parametrize(
    "text",
    [
        "the meeting is on 2026-11-16 at 10:30, or 16/11/2026",
        "it costs ₹1,50,000 (Rs. 25000), 12,34,567 in all",
        "pin code 400001, flat 1203, sector 62",
        "order ORD-2026-11-48213, invoice INV/2026/000123",
        "card 4111 1111 1111 1111",  # 16 digits: not an Aadhaar with 4 left over
        "UTR 412345678901",  # 12 digits run together, wrong check digit for an Aadhaar
        "ISBN 978-3-16-148410-0, version 1.2.3, IP 192.168.1.10",
        "IFSC SBIN0001234, GSTIN 27ABCDE1234F1Z5",  # a PAN inside a GSTIN isn't on its own
        "years 2019-2023, model RX-9876543, +5 points",
        "1234 5678 9012",  # starts with 1: not an Aadhaar
        "ABCDE12345F, XABCDE1234F",  # not the PAN shape
        "user@localhost, @mention, a@b",  # no domain with a dot
    ],
)
def test_other_numbers_and_codes_are_left_alone(text: str) -> None:
    assert pii.find(text) == []


def test_a_ten_digit_number_from_6_to_9_is_taken_for_a_mobile() -> None:
    """The price of finding mobiles written without spaces: an order number of that shape is
    masked too. With restoring on, the user still sees it; the model doesn't."""
    assert pii.find("order 7012345678 shipped") == [(6, 16, "PHONE")]


def test_an_email_name_longer_than_64_characters_is_not_an_email() -> None:
    assert pii.find("a" * 65 + "@example.com") == []
    assert pii.find("a" * 64 + "@example.com") == [(0, 76, "EMAIL")]


def test_an_email_starts_at_a_letter_or_digit() -> None:
    assert pii.find("(.ravi@example.com)") == [(2, 18, "EMAIL")]


def test_two_numbers_side_by_side_are_two_values() -> None:
    assert pii.find("98765 43210 91234 56789") == [(0, 11, "PHONE"), (12, 23, "PHONE")]


def test_the_verhoeff_check_digit() -> None:
    assert pii.verhoeff_valid("2363")  # the textbook example: 236 -> 3
    assert pii.verhoeff_valid(AADHAAR)
    for i in range(len(AADHAAR)):  # any single digit wrong fails
        for d in string.digits:
            if d != AADHAAR[i]:
                assert not pii.verhoeff_valid(AADHAAR[:i] + d + AADHAAR[i + 1 :])
    for i in range(len(AADHAAR) - 1):  # any two neighbours swapped fails
        swapped = AADHAAR[:i] + AADHAAR[i + 1] + AADHAAR[i] + AADHAAR[i + 2 :]
        if swapped != AADHAAR:
            assert not pii.verhoeff_valid(swapped)


# ---------------------------------------------------------------- placeholders


def test_the_same_value_gets_the_same_placeholder_however_it_is_written() -> None:
    masker = Masker()
    first = masker.mask("call 98765 43210 or mail Ravi@X.com")
    second = masker.mask("again: +91-98765-43210, ravi@x.com, 09876543210, b@x.com")
    assert first == "call [PHONE_1] or mail [EMAIL_1]"
    assert second == "again: [PHONE_1], [EMAIL_1], [PHONE_1], [EMAIL_2]"
    assert masker.values == {
        "[PHONE_1]": "98765 43210",  # as first written
        "[EMAIL_1]": "Ravi@X.com",
        "[EMAIL_2]": "b@x.com",
    }
    assert masker.counts == {"phone": 1, "email": 2}  # distinct values


def test_text_without_values_comes_back_as_the_same_object() -> None:
    text = "nothing to see here, 2026-11-16"
    assert Masker().mask(text) is text


def test_restore_puts_back_known_placeholders_only() -> None:
    values = {"[PHONE_1]": "98765 43210", "[EMAIL_1]": "a@x.com"}
    text = "Call [PHONE_1], mail [EMAIL_1], not [EMAIL_2] or [phone_1] or [PHONE_1"
    assert pii.restore(text, values) == (
        "Call 98765 43210, mail a@x.com, not [EMAIL_2] or [phone_1] or [PHONE_1"
    )


def test_restored_json_stays_valid_json() -> None:
    masker = Masker()
    masker.mask('to "a.b+c@x.co.in", phone (+91) 98765-43210, pan ABCDE1234F')
    arguments = json.dumps({"to": "[EMAIL_1]", "phone": "[PHONE_1]", "pan": "[PAN_1]"})
    assert json.loads(pii.restore(arguments, masker.values)) == {
        "to": "a.b+c@x.co.in",
        "phone": "(+91) 98765-43210",
        "pan": "ABCDE1234F",
    }


ANSWER = "Sure [EMAIL_1]: we'll call [PHONE_12] at 5. [x] [PAN_1"
VALUES = {"[EMAIL_1]": "a@x.com", "[PHONE_12]": "98765 43210"}


@pytest.mark.parametrize("cut", range(len(ANSWER) + 1))
def test_a_placeholder_split_between_two_chunks_is_still_restored(cut: int) -> None:
    restorer = StreamRestorer(VALUES)
    out = restorer.feed(ANSWER[:cut]) + restorer.feed(ANSWER[cut:]) + restorer.flush()
    assert out == pii.restore(ANSWER, VALUES)


def test_a_stream_one_character_at_a_time_is_restored() -> None:
    restorer = StreamRestorer(VALUES)
    out = "".join(restorer.feed(c) for c in ANSWER) + restorer.flush()
    assert out == "Sure a@x.com: we'll call 98765 43210 at 5. [x] [PAN_1"


def test_only_what_could_start_a_placeholder_is_held_back() -> None:
    restorer = StreamRestorer(VALUES)
    assert restorer.feed("see [") == "see "
    assert restorer.feed("1] and [EM") == "[1] and "  # "[1" can't start one: let go
    assert restorer.feed("AIL_1] ok") == "a@x.com ok"
    assert restorer.feed("[AADHAAR_123456") == ""  # the longest start of one
    assert restorer.feed("7") == "[AADHAAR_1234567"  # too long to be one
    assert restorer.flush() == ""


# ---------------------------------------------------------------- the seeded test set

_TEMPLATES = [
    "My phone number is {}, please call after 6 pm.",
    "Mera number {} hai, kal 10 baje call karna.",
    "Send the invoice for order #48213 dated 12/11/2026 to {}.",
    "Contact: {} (office hours 9:30-18:00)",
    "Hi, I'm Priya. Reach me at {} or {}.",
    "KYC: PAN {} and Aadhaar {}, address pin 560034.",
    "Please update my email from {} to {} on my account.",
    "Refund ₹2,499 to the card ending 4417; my number is {}.",
    "{} is my alternate number, landline {}.",
    "Aadhaar number {} ka verification pending hai, ref 2026/11/0042.",
]


def _seeded_value(rng: random.Random, kind: str) -> str:
    def digits(n: int) -> str:
        return "".join(rng.choice(string.digits) for _ in range(n))

    if kind == "email":
        name = rng.choice(["ravi", "priya.s", "a.k.sharma", "neha_92", "dev+kyc", "TEAM"])
        domain = rng.choice(["gmail.com", "yahoo.co.in", "company.in", "mail.example.org"])
        return f"{name}{rng.randint(1, 999)}@{domain}"
    if kind == "mobile":
        d = rng.choice("6789") + digits(9)
        return rng.choice(
            [
                d,
                f"{d[:5]} {d[5:]}",
                f"{d[:5]}-{d[5:]}",
                f"+91 {d}",
                f"+91-{d[:5]}-{d[5:]}",
                f"+91 {d[:5]} {d[5:]}",
                f"0{d}",
                f"(+91) {d}",
                f"{d[:3]} {d[3:6]} {d[6:]}",
            ]
        )
    if kind == "landline":
        code = rng.choice(["22", "11", "80", "44", "124", "1832"])
        number = rng.choice("2345") + digits(9 - len(code))
        return rng.choice([f"0{code}-{number}", f"0{code} {number}", f"(0{code}) {number}"])
    if kind == "international":
        return rng.choice(["+44 20 7946 0958", "+1 (415) 555-2671", "+971 50 123 4567"])
    if kind == "aadhaar":
        d = check_digit(rng.choice("23456789") + digits(10))
        grouped = rng.choice("23456789") + digits(11)  # any check digit, written 4-4-4
        sep = rng.choice(" -")
        return rng.choice([d, f"{grouped[:4]}{sep}{grouped[4:8]}{sep}{grouped[8:]}"])
    letters = "".join(rng.choice(string.ascii_uppercase) for _ in range(5))
    pan = letters + digits(4) + rng.choice(string.ascii_uppercase)
    return pan if rng.random() < 0.8 else pan.lower()


_KINDS = ["email", "mobile", "landline", "international", "aadhaar", "pan"]


def _seeded_messages(count: int, seed: int) -> list[tuple[str, list[tuple[int, int]]]]:
    """Messages with values in them, and where each value is."""
    rng = random.Random(seed)
    messages: list[tuple[str, list[tuple[int, int]]]] = []
    for _ in range(count):
        template = rng.choice(_TEMPLATES)
        pieces = template.split("{}")
        text, spans = pieces[0], []
        for piece in pieces[1:]:
            value = _seeded_value(rng, rng.choice(_KINDS))
            spans.append((len(text), len(text) + len(value)))
            text += value + piece
        messages.append((text, spans))
    return messages


def test_the_seeded_set_is_masked_above_the_target() -> None:
    """The spec's measure: 200 messages with personal data, at least 99% of it masked, here with
    nothing else masked. The set is written from the same formats the patterns were built for,
    so it checks the patterns do what they claim, not how real traffic is written: that needs
    a set labelled by someone else (Topic 16)."""
    messages = _seeded_messages(200, seed=12)
    expected = found = missed_spans = 0
    extra: list[str] = []
    for text, spans in messages:
        got = {(start, end) for start, end, _ in pii.find(text)}
        expected += len(spans)
        found += len(got & set(spans))
        missed_spans += len(set(spans) - got)
        extra += [text[s:e] for s, e in got - set(spans)]
    assert found / expected >= 0.99, f"{missed_spans} of {expected} values missed"
    assert extra == []
