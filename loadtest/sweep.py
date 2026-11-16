"""Picks the semantic cache's similarity threshold on labelled question pairs, offline.

    python loadtest/sweep.py qqp.jsonl [--skip 3000]

Uses QQP rows after --skip (traffic.py builds the replay from the rows before it, so the
threshold isn't tuned on the replay). For each threshold: precision = share of matches that
are true duplicates (a wrong match serves one question's answer to another), recall = share of
duplicates that match. A pair matches as in the gateway: both fit the embedder, cosine at or
above the threshold, and the same numbers and negations (cache/match.py).
"""

import argparse
import json

import numpy as np

from llm_gateway.cache.embedder import load_embedder
from llm_gateway.cache.match import same_specifics
from llm_gateway.config import get_settings


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("qqp")
    p.add_argument("--skip", type=int, default=3000)
    args = p.parse_args()
    embedder = load_embedder(get_settings().cache_embedder_dir, workers=1)
    assert embedder is not None, "run gateway-admin fetch-embedder first"
    with open(args.qqp) as f:
        pairs = [json.loads(line) for line in f][args.skip :]
    sims, labels, same = [], [], []
    for row in pairs:
        a, b = row["question1"].strip(), row["question2"].strip()
        if embedder.tokens(a) is None or embedder.tokens(b) is None:
            continue  # too long: the gateway would only match it exactly
        va = np.frombuffer(embedder.embed_now(a), dtype=np.float32)
        vb = np.frombuffer(embedder.embed_now(b), dtype=np.float32)
        sims.append(float(va @ vb))
        labels.append(row["label"] == 1)
        same.append(same_specifics(a, b))
    s, y, g = np.array(sims), np.array(labels), np.array(same)
    print(
        f"{len(s)} pairs ({y.sum()} duplicates); duplicates' cosine p10/p50 "
        f"{np.percentile(s[y], 10):.3f}/{np.median(s[y]):.3f}, others' p50/p90 "
        f"{np.median(s[~y]):.3f}/{np.percentile(s[~y], 90):.3f}"
    )
    print("threshold  matches  precision  recall")
    for t in (0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98):
        hit = (s >= t) & g
        n = int(hit.sum())
        precision = (hit & y).sum() / n if n else float("nan")
        print(f"{t:9.2f}  {n:7}  {precision:9.3f}  {(hit & y).sum() / y.sum():6.3f}")


if __name__ == "__main__":
    main()
