"""Was each cache hit's answer right for the request? Reads a replay's traffic and results.

    python loadtest/cache_check.py traffic.jsonl results.jsonl [--sheet hits.csv]

The stub tags every answer with the question it was written for, so a hit shows which earlier
request's answer it reused. Labels: "same text"; "duplicate" or "different" when QQP labelled
the two questions; "unlabelled" otherwise (two QQP questions nobody compared: almost surely
different, but that's for a person to say). The sheet holds 100 random hits for the human
check the spec asks for: fill in the last column with y or n.
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from traffic import qid


def label(asked: str, tag: str, questions: dict, lookalikes: set) -> str:
    if qid(asked) == tag:
        return "same text"
    a, b = questions.get(qid(asked)), questions.get(tag)
    if a and b and a["concept"] == b["concept"]:
        return "duplicate"
    if (qid(asked), tag) in lookalikes or (tag, qid(asked)) in lookalikes:
        return "different"
    return "unlabelled"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("traffic")
    p.add_argument("results")
    p.add_argument("--sheet", default="hits.csv")
    args = p.parse_args()
    with open(Path(args.traffic).with_name("questions.json")) as f:
        known = json.load(f)
    questions, lookalikes = known["questions"], {tuple(x) for x in known["lookalikes"]}
    with open(args.traffic) as t, open(args.results) as r:
        pairs = [(json.loads(a), json.loads(b)) for a, b in zip(t, r, strict=True)]
    hits = []
    for row, res in pairs:
        if res["cache"] in ("exact_hit", "semantic_hit"):
            asked = row["body"]["messages"][-1]["content"]
            tag = res["tag"]
            written_for = questions.get(tag, {}).get("text", asked if qid(asked) == tag else "?")
            hits.append(
                (res["feature"], asked, written_for, label(asked, tag, questions, lookalikes))
            )
    counts = Counter(h[3] for h in hits)
    wrong = counts["different"]
    print(f"{len(hits)} hits: {dict(counts)}")
    print(
        f"labelled correctness {100 * (1 - wrong / (len(hits) - counts['unlabelled'])):.2f}% "
        f"(unlabelled left out); every unlabelled one wrong: "
        f"{100 * (1 - (wrong + counts['unlabelled']) / len(hits)):.2f}%"
    )
    for h in hits:
        if h[3] != "same text":
            print(f"  [{h[3]}] {h[1]!r}  <-  {h[2]!r}")
    sample = random.Random(16).sample(hits, min(100, len(hits)))
    with open(args.sheet, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["feature", "asked", "answer written for", "auto label", "right? (y/n)"])
        out.writerows([*h, ""] for h in sample)
    print(f"wrote {len(sample)} random hits to {args.sheet}")


if __name__ == "__main__":
    main()
