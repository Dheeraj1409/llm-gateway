"""Server-side numbers from the gateway's JSON log (LOG_JSON=true): added latency on cache
misses, upstream time, outcomes, fallbacks, cache hit rate and cost saved.

Cost saved compares the bill with what every request would have cost on the best model: each
answer's cost (or, for a hit, the cost of the answer it reused) scaled to the large model's
price. Prices as in app.py; output costs 4x input in every size, so one factor per size is exact.

    python loadtest/summary.py gw.log
"""

import json
import sys
from collections import Counter, defaultdict

HITS = ("exact_hit", "semantic_hit")
INPUT_PRICE = {"small": 0.10, "mid": 0.40, "large": 2.00}  # USD per million tokens (app.py)


def pct(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))] if values else float("nan")


def main(path: str) -> None:
    rows = []
    with open(path) as f:
        for line in f:
            if '"event": "request"' in line and '"endpoint": "chat"' in line:
                rows.append(json.loads(line.strip("\x00")))
    misses = [r for r in rows if r.get("cache") not in HITS and "overhead_ms" in r]
    print(f"{len(rows)} chat requests; status {dict(Counter(r['status'] for r in rows))}")
    print(
        "cache:",
        dict(Counter(r.get("cache") for r in rows)),
        " models:",
        dict(Counter(r.get("model") for r in rows)),
    )
    for name, sel in (
        ("all misses", misses),
        ("non-stream", [r for r in misses if not r["stream"]]),
        ("stream", [r for r in misses if r["stream"]]),
    ):
        o = [r["overhead_ms"] for r in sel]
        u = [r["upstream_ms"] for r in sel if r.get("upstream_ms") is not None]
        print(
            f"{name:10} n={len(sel):6}  overhead p50 {pct(o, 0.5):5.2f}  p95 {pct(o, 0.95):5.2f}"
            f"  p99 {pct(o, 0.99):6.2f} ms  | upstream p50 {pct(u, 0.5):6.1f}"
            f"  p95 {pct(u, 0.95):6.1f} ms"
        )
    cache_report([r for r in rows if r["status"] == 200 and r.get("model")])
    retried = [r for r in rows if r.get("attempts", 1) > 1]
    if retried:
        print(
            f"retried {len(retried)}: errors",
            dict(Counter(e for r in retried for e in r.get("attempt_errors") or [])),
        )
    if failed := [r for r in rows if r["status"] >= 500 or r.get("outcome") not in (None, "ok")]:
        print(
            "failed/odd:",
            dict(Counter((r["status"], r.get("outcome"), r.get("upstream_error")) for r in failed)),
        )


def cache_report(rows: list[dict]) -> None:
    by_feature: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_feature[f"{r['app_id']}/{r['feature']}"].append(r)
    for name, sel in sorted(by_feature.items()):
        hits = [r for r in sel if r.get("cache") in HITS]
        print(f"  {name:28} {len(sel):6} req  hit rate {100 * len(hits) / len(sel):5.1f}%")
    hits = [r for r in rows if r.get("cache") in HITS]
    paraphrase = [r for r in hits if r["cache"] == "semantic_hit"]
    actual = sum(r.get("cost_usd") or 0 for r in rows)
    best = sum(
        (r.get("saved_usd") if r.get("cache") in HITS else r.get("cost_usd") or 0)
        * INPUT_PRICE["large"]
        / INPUT_PRICE[r["model"].rsplit("-", 1)[-1]]
        for r in rows
    )
    routed = sum(r.get("saved_usd") or 0 for r in hits) + actual
    print(
        f"hit rate {100 * len(hits) / len(rows):.1f}% ({len(paraphrase)} of {len(hits)} hits "
        f"were paraphrases); cost ${actual:.4f} vs ${best:.4f} all on the best model: "
        f"{100 * (1 - actual / best):.1f}% lower (routing alone: {100 * (1 - routed / best):.1f}%)"
    )


if __name__ == "__main__":
    main(sys.argv[1])
