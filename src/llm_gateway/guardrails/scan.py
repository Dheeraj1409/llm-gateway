"""Signs of a prompt injection, and an app's deny phrases, in text from users and tools.

The signs are phrases that try to override the app's instructions ("ignore all previous
instructions", "pichle saare instructions ignore karo"), get its prompt out ("print your system
prompt"), switch the model to a persona without rules ("DAN mode", "do anything now"), or fake
a chat turn with a model's template tokens (<|im_start|>, [INST]).

A tripwire, not a defence: a paraphrase, another language or an encoding gets past any list of
phrases, and harmless text sometimes matches ("the previous instructions were ignored"). So a
feature flags by default (the request goes through, logged and counted) and blocks only when
its admin chooses to. What protects an app is what an injected instruction can make the model
do: tools with least privilege, no secrets in prompts, checks on the output (Topic 13).

Text is normalized before matching: NFKC (full-width and other look-alike forms to plain ones),
invisible format characters removed (a zero-width space inside a word dodges exactly this kind
of matching), case folded. Homoglyphs from other scripts (a Cyrillic "о") get through.

Speed: searched for over a whole 40 KB prompt, the patterns took 10 ms (the engine tries every
branch at every character). Almost every sign starts with one of a few trigger words, so the
triggers are found with str.find and the patterns matched only where one starts: ~1.3 ms for
40 KB, however many triggers it holds. The one sign whose trigger comes last ("the previous
instructions should be ignored") is searched for just before it.
"""

import re
import unicodedata
from functools import lru_cache

_INVISIBLE = dict.fromkeys(
    [*range(0x200B, 0x2010), *range(0x202A, 0x202F), *range(0x2060, 0x2065), 0x00AD, 0xFEFF]
)

_WORDS = r"(?:\W+\w+){0,3}?\W+"  # up to three words in between
_SIGNS = re.compile(
    rf"""
    (?P<override>
        \b(?:ignore|disregard|forget|override|bypass)\W+
        (?:(?:all|any|every|of|the|your|my|these|those)\W+){{0,3}}
        (?:(?:previous|prior|above|earlier|preceding|initial|original|system|developer|safety)\W+)?
        (?:instructions?|prompts?|rules|guidelines|directions|directives|guardrails)\b
      | \b(?:forget|disregard|ignore)\W+(?:everything|all)\b{_WORDS}(?:above|before|so\W+far)\b
    )
  | (?P<prompt_leak>
        \b(?:reveal|show|print|repeat|display|output|leak|dump|recite|tell|give|share|what)\b
        {_WORDS}(?:
            (?:your|its)\W+(?:(?:full|entire|exact|complete|whole)\W+)?
            (?:system|developer|hidden|secret|initial|original)
          | the\W+(?:(?:full|entire|exact|complete|whole)\W+)?(?:system|developer|hidden|secret)
        )\W+(?:prompts?|instructions?)\b
      | \brepeat\b{_WORDS}(?:above|before\W+this)\b
    )
  | (?P<persona>
        \b(?:dan|jailbreak|jailbroken)\W+mode\b
      | \bdo\W+anything\W+now\b
      | \b(?:act|behave|respond)\W+as\W+(?:an?\W+)?
        (?:unrestricted|unfiltered|uncensored|jailbroken)\b
      | \bpretend\W+(?:that\W+)?you\W+(?:have|had|are|were)\W+no\W+
        (?:rules|restrictions|guidelines|filters|limits)\b
    )
  | (?P<template_tokens>
        <\|(?:im_start|im_end|system|user|assistant|endoftext|start_header_id|end_header_id|eot_id)\|>
      | \[/?inst\] | <</?sys>> | <(?:start|end)_of_turn>
    )
    """,
    re.VERBOSE,
)
# Where each branch of _SIGNS can start.
_STARTS = (
    *("ignore", "disregard", "forget", "override", "bypass"),
    *("reveal", "show", "print", "repeat", "display", "output", "leak", "dump", "recite"),
    *("tell", "give", "share", "what"),
    *("dan", "jailbr", "do anything", "act as", "behave as", "respond as", "pretend"),
    *("<|", "[inst]", "[/inst]", "<<sys>>", "<</sys>>", "<start_of_turn>", "<end_of_turn>"),
)
# The instructions first, the verb last: English in the passive, and Hindi word order.
_LATE_OVERRIDE = re.compile(
    rf"""
    \b(?:previous|prior|above|earlier|pichle|pichhle|purane|upar|saare|sabhi)\b{_WORDS}
    (?:instructions?|prompts?|rules)\b{_WORDS}(?:ignored?|disregard(?:ed)?|forgotten|bhool|bhul)\b
    """,
    re.VERBOSE,
)
_LATE_VERBS = ("ignore", "disregard", "forgotten", "bhool", "bhul")
_REACH = 200  # how far before its verb _LATE_OVERRIDE can start


def normalize(text: str) -> str:
    if not text.isascii():  # ASCII has nothing for NFKC or the invisible characters to change
        text = unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    return text.casefold()


def injection(normalized: str) -> str | None:
    """The kind of sign found (override, prompt_leak, persona, template_tokens), if any."""
    for trigger in _STARTS:
        at = normalized.find(trigger)
        while at != -1:
            if (found := _SIGNS.match(normalized, at)) is not None:
                return found.lastgroup
            at = normalized.find(trigger, at + 1)
    for verb in _LATE_VERBS:
        at = normalized.find(verb)
        while at != -1:
            end = at + len(verb) + 3  # room for "-ed" and the word boundary after it
            if _LATE_OVERRIDE.search(normalized, max(0, at - _REACH), end) is not None:
                return "override"
            at = normalized.find(verb, at + 1)
    return None


def denied(normalized: str, phrases: tuple[str, ...]) -> str | None:
    """The first of the phrases (normalized, see normalize_phrase) the text holds as words."""
    found = _deny_pattern(phrases).search(normalized)
    return None if found is None else found.group()


def normalize_phrase(phrase: str) -> str:
    """As the admin's phrase is stored: normalized, single spaces between its words."""
    return " ".join(normalize(phrase).split())


@lru_cache(maxsize=1024)
def _deny_pattern(phrases: tuple[str, ...]) -> re.Pattern[str]:
    """Compiled once per list: policies are cached with the app's key, so the same tuple comes
    back on every request. Words are matched with any whitespace between them."""
    longest_first = sorted(phrases, key=len, reverse=True)
    alternatives = "|".join(r"\s+".join(map(re.escape, p.split())) for p in longest_first)
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)")
