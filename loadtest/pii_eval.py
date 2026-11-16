"""PII masking on a labelled set nobody here wrote: ai4privacy's open-pii-masking-500k.

    python loadtest/pii_eval.py --data pii.jsonl [--messages 200]

Fetches random pages of its validation split (once, into --data) and keeps the messages that
hold an email or a phone number, its two labels the gateway's detectors cover. A message
counts as masked when every labelled email and phone in it lies inside a span pii.find returns.
Its texts are generated in many languages and regions, so its phone numbers come in other
countries' formats too; the detector is built for Indian numbers and for any number written
with a +, and misses are listed so they can be judged. Aadhaar and PAN aren't in its labels.
"""

import argparse
import ast
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path

from llm_gateway.guardrails.pii import find

DATASET = "dataset=ai4privacy/open-pii-masking-500k-ai4privacy&config=default&split=validation"
API = "https://datasets-server.huggingface.co"
LABELS = {"EMAIL": "email", "TELEPHONENUM": "phone"}


def get(path: str) -> dict:
    with urllib.request.urlopen(f"{API}/{path}", timeout=60) as r:
        return json.load(r)


def fetch(path: Path, messages: int) -> None:
    total = get(f"size?{DATASET.rsplit('&split', 1)[0]}")["size"]["splits"]
    rows = next(s["num_rows"] for s in total if s["split"] == "validation")
    rng, kept = random.Random(16), 0
    with path.open("w") as f:
        while kept < messages:
            page = get(f"rows?{DATASET}&offset={rng.randrange(rows - 100)}&length=100")
            for item in page["rows"]:
                row = item["row"]
                mask = row["privacy_mask"]  # a list, or the list written as a string
                spans = mask if isinstance(mask, list) else ast.literal_eval(mask)
                if any(s["label"] in LABELS for s in spans):
                    f.write(
                        json.dumps(
                            {
                                "text": row["source_text"],
                                "spans": spans,
                                "language": row["language"],
                                "region": row["region"],
                            }
                        )
                    )
                    f.write("\n")
                    kept += 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="pii.jsonl")
    p.add_argument("--messages", type=int, default=200)
    args = p.parse_args()
    data = Path(args.data)
    if not data.exists():
        fetch(data, args.messages)
    with data.open() as f:
        rows = [json.loads(line) for line in f][: args.messages]
    found, missed, messages_ok = Counter(), [], 0
    for row in rows:
        detected = find(row["text"])
        ok = True
        for s in row["spans"]:
            if s["label"] not in LABELS:
                continue
            hit = any(a <= s["start"] and s["end"] <= b for a, b, _ in detected)
            found[(LABELS[s["label"]], hit)] += 1
            if not hit:
                ok = False
                missed.append((LABELS[s["label"]], s["value"], row["region"]))
        messages_ok += ok
    print(
        f"{len(rows)} messages: {messages_ok} fully masked ({100 * messages_ok / len(rows):.1f}%)"
    )
    for kind in ("email", "phone"):
        hit, miss = found[(kind, True)], found[(kind, False)]
        print(f"  {kind}: {hit}/{hit + miss} values masked ({100 * hit / max(1, hit + miss):.1f}%)")
    print("regions:", dict(Counter(r["region"] for r in rows).most_common(12)))
    for kind, value, region in missed:
        print(f"  missed {kind} [{region}]: {value!r}")


if __name__ == "__main__":
    main()
