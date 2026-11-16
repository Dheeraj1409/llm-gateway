"""Server-side numbers from the gateway's JSON log (LOG_JSON=true): added latency on cache
misses, upstream time, outcomes, fallbacks.

    python loadtest/summary.py gw.log
"""

import json
import sys
from collections import Counter


def pct(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))] if values else float("nan")


def main(path: str) -> None:
    rows = []
    with open(path) as f:
        for line in f:
            if '"event": "request"' in line and '"endpoint": "chat"' in line:
                rows.append(json.loads(line.strip("\x00")))
    misses = [r for r in rows if r.get("cache") != "hit" and "overhead_ms" in r]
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


if __name__ == "__main__":
    main(sys.argv[1])
