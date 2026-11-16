"""Checks a semantic match must pass besides the similarity threshold.

Sentence embeddings barely move when a number or a negation changes. Measured with the cache's
embedder: "Is it safe to take ibuprofen while pregnant?" vs "...unsafe..." scores 0.985,
"section 12 of the IT Act" vs "section 13" 0.934, while true paraphrases score from 0.85. Live,
"Is it not safe to eat raw eggs?" scored 0.993 against "Is it safe to eat raw eggs?", whose
stored answer was "No". No threshold separates those, so two questions match only if they hold
the same numbers and the same negation words. Swapped arguments ("USD to INR" vs "INR to USD",
0.940) and antonyms ("safe"/"unsafe") still get through: features where those occur should
stay on exact matching.
"""

import re

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_NEGATIONS = frozenset(
    {"no", "not", "never", "none", "nothing", "nobody", "neither", "nor", "without", "cannot"}
)


def same_specifics(a: str, b: str) -> bool:
    return _specifics(a) == _specifics(b)


def _specifics(text: str) -> tuple[list[str], list[str]]:
    text = text.lower().replace("’", "'")
    numbers = sorted(_NUMBER.findall(text.replace(",", "")))
    negations = sorted(w for w in _WORD.findall(text) if w in _NEGATIONS or w.endswith("n't"))
    return numbers, negations
