"""Builds the replay traffic: the four apps that will call the gateway, as a stand-in for their
recorded traffic until they exist.

    python loadtest/traffic.py --qqp qqp.jsonl --out traffic.jsonl [--seconds 600] [--rate 20]

Writes traffic.jsonl ({"t", "app", "body"} per request, Poisson arrivals at --rate) and
questions.json next to it (for cache_check.py). Only regulatory-rag's questions repeat across
users. They come from Quora Question Pairs (QQP, GLUE validation split, fetched on first use):
real questions, each pair labelled duplicate or not by people. A duplicate pair is one question
asked two ways; a non-duplicate pair is two questions that look alike, which is what a semantic
cache gets wrong. Which question gets asked follows a Zipf law over questions (alpha 0.8,
the low end of what search query logs show), and a duplicate pair's question is asked either
way at random. The other features don't repeat, except careerpilot users re-running a match.
Prompt sizes, tiers and answer lengths per feature are assumptions, stated in FEATURES.
"""

import argparse
import hashlib
import itertools
import json
import random
import urllib.request
from pathlib import Path

ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=nyu-mll/glue&config=qqp"
    "&split=validation&offset={offset}&length=100"
)
# (app, feature): share of requests, tier, share streamed, temperature, max_tokens
FEATURES = {
    ("regulatory-rag", "answer"): (0.35, "standard", 1.0, 0.2, 300),
    ("careerpilot", "match"): (0.15, "lite", 0.0, 0.0, 200),
    ("careerpilot", "cover-letter"): (0.10, "pro", 1.0, 0.8, 500),
    ("blog-writer", "outline"): (0.10, "standard", 0.0, 0.3, 300),
    ("blog-writer", "draft"): (0.10, "pro", 1.0, 0.9, 1500),
    ("voice-agent", "turn"): (0.20, "lite", 1.0, 0.6, 60),
}
USERS = {"regulatory-rag": 2000, "careerpilot": 500, "blog-writer": 200, "voice-agent": 1000}
RERUN = 0.15  # share of careerpilot matches that re-send the user's previous match
ZIPF_ALPHA = 0.8
WORDS = (
    "the policy requires each report to include customer risk review data controls within "
    "period notice audit team owner process market product role skill project experience lead "
    "build design support quality service growth plan budget content reader search topic "
    "draft section summary call order account issue update guide rule section scope"
).split()


def fetch_qqp(path: Path, rows: int) -> None:
    with path.open("w") as f:
        for offset in range(0, rows, 100):
            with urllib.request.urlopen(ROWS_URL.format(offset=offset), timeout=30) as r:
                for row in json.load(r)["rows"]:
                    f.write(json.dumps(row["row"]) + "\n")


def qid(text: str) -> str:
    """The id the stub tags its answer with: the asked message's hash."""
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def filler(seed: object, chars: int) -> str:
    rng = random.Random(str(seed))
    words: list[str] = []
    while sum(len(w) + 1 for w in words) < chars:
        words.append(rng.choice(WORDS))
    return " ".join(words)


def concepts(pairs: list[dict]) -> tuple[list[list[str]], list[tuple[str, str]]]:
    """Each concept is one question, asked one or two ways; plus the look-alike pairs."""
    groups, lookalikes = [], []
    for p in pairs:
        q1, q2 = p["question1"].strip(), p["question2"].strip()
        if p["label"] == 1:
            groups.append([q1, q2])
        else:
            groups += [[q] for q in (q1, q2)]
            lookalikes.append((qid(q1), qid(q2)))
    return groups, lookalikes


def body(app: str, feature: str, user: int, messages: list[dict], rng: random.Random) -> dict:
    _, tier, streamed, temperature, max_tokens = FEATURES[(app, feature)]
    return {
        "model": tier,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": rng.random() < streamed,
        "gateway": {"user_id": f"{app}-{user}", "feature": feature},
    }


class Builder:
    def __init__(self, groups: list[list[str]], seed: int) -> None:
        self.rng = random.Random(seed)
        self.groups = groups
        self.rng.shuffle(self.groups)  # popularity rank, unrelated to QQP's order
        weights = (1 / (rank + 1) ** ZIPF_ALPHA for rank in range(len(groups)))
        self.cum_weights = list(itertools.accumulate(weights))
        self.last_match: dict[int, dict] = {}
        self.rag_system = "You answer compliance questions from the policy below.\n" + filler(
            "rag", 3000
        )
        self.voice_system = "You are a friendly phone assistant. Keep answers short.\n" + filler(
            "voice", 500
        )
        self.n = 0

    def request(self, app: str, feature: str) -> dict:
        rng, self.n = self.rng, self.n + 1
        user = rng.randrange(USERS[app])
        if feature == "answer":
            question = rng.choice(rng.choices(self.groups, cum_weights=self.cum_weights)[0])
            messages = [
                {"role": "system", "content": self.rag_system},
                {"role": "user", "content": question},
            ]
        elif feature == "match":
            if user in self.last_match and rng.random() < RERUN:
                return self.last_match[user]
            job = rng.randrange(10**6)
            messages = [
                {"role": "system", "content": "Score how well the resume fits the job, 0-100."},
                {
                    "role": "user",
                    "content": f"Resume:\n{filler(('cv', user), 2500)}\n\nJob:\n"
                    + filler(("job", job), 1500),
                },
            ]
            self.last_match[user] = body(app, feature, user, messages, rng)
            return self.last_match[user]
        elif feature == "turn":
            turns = [
                {"role": "user" if i % 2 == 0 else "assistant", "content": filler((self.n, i), 150)}
                for i in range(5)
            ]
            messages = [{"role": "system", "content": self.voice_system}, *turns]
        else:
            size = {"cover-letter": 2000, "outline": 600, "draft": 3000}[feature]
            messages = [
                {"role": "user", "content": f"Write the {feature}. " + filler(self.n, size)}
            ]
        return body(app, feature, user, messages, rng)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--qqp", default="qqp.jsonl", help="QQP rows; fetched if missing")
    p.add_argument("--pairs", type=int, default=3000, help="the first N rows feed the traffic")
    p.add_argument("--out", default="traffic.jsonl")
    p.add_argument("--seconds", type=float, default=600)
    p.add_argument("--rate", type=float, default=20)
    p.add_argument("--seed", type=int, default=16)
    args = p.parse_args()
    qqp = Path(args.qqp)
    if not qqp.exists():
        fetch_qqp(qqp, 5000)  # rows 3000+ are kept apart for sweep.py
    with qqp.open() as f:
        pairs = [json.loads(line) for line in f][: args.pairs]
    groups, lookalikes = concepts(pairs)
    builder = Builder(groups, args.seed)
    names, shares = list(FEATURES), [v[0] for v in FEATURES.values()]
    t, n = 0.0, 0
    with open(args.out, "w") as f:
        while (t := t + builder.rng.expovariate(args.rate)) < args.seconds:
            app, feature = builder.rng.choices(names, shares)[0]
            row = {"t": round(t, 4), "app": app, "body": builder.request(app, feature)}
            f.write(json.dumps(row) + "\n")
            n += 1
    questions = {qid(q): {"text": q, "concept": i} for i, g in enumerate(groups) for q in g}
    with open(Path(args.out).with_name("questions.json"), "w") as f:
        json.dump({"questions": questions, "lookalikes": lookalikes}, f)
    print(
        f"{n} requests over {args.seconds:.0f} s; {len(groups)} questions, "
        f"{sum(len(g) == 2 for g in groups)} asked two ways, {len(lookalikes)} look-alike pairs"
    )


if __name__ == "__main__":
    main()
