"""Print every goal of sec23-brand-abuse-pipeline next to its budget.

The numbers come from the pipeline counters and from the snapshot itself, so
they are readable even while the summary is still missing fields.

Usage:
    python tools/bench.py
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from corpus import make_corpus, malformed_rows, quality, truth_of  # noqa: E402

import bapipe  # noqa: E402

S_7101 = 7801
S_7113 = 7813
S_7201 = 7901
S_7203 = 7903
S_7204 = 7904
S_7205 = 7905
S_7206 = 7906
S_7207 = 7907
S_7208 = 7908
S_7301 = 8001
S_7303 = 8003
S_7305 = 8005
S_7307 = 8007
S_7309 = 8009
S_7311 = 8011
S_7321 = 8021
S_7331 = 8031
S_7341 = 8041
S_7351 = 8051
S_7361 = 8061
S_7371 = 8071
S_7401 = 8101
S_5101 = 5801
S_5201 = 5901
S_5202 = 5902
S_5203 = 5903
S_5205 = 5905
S_4242 = 4942
S_9001 = 9701

BYTES_MAX = 1244
INDEX_OPS_MAX = 6300
CACHE_CAPACITY = 64
INDEX_KEYS = 54

PROFILES = {
    "small": {"rows": 600, "queries": 300, "f1": 0.789,
              "query_ops": 1746, "ingest_ops": 2027},
    "large": {"rows": 1200, "queries": 600, "f1": 0.761,
              "query_ops": 3321, "ingest_ops": 11340},
}


def consistency_gaps(pipe):
    gaps = 0
    for family, value, n, f in pipe.cache.entries():
        stat = pipe.index.examine(family, value)
        if (n, f) != (stat["n"], stat["f"]):
            gaps += 1
    return gaps


def run(scale):
    profile = PROFILES[scale]
    rows = profile["rows"]
    queries = profile["queries"]
    seed = S_7101 if scale == "large" else S_5201
    train, test = make_corpus(seed, rows, queries)
    truth = truth_of(test)
    out = bapipe.run(train, test, truth)
    recall, precision, f1 = quality(out["decisions"], truth)

    pipe = bapipe.Pipeline()
    pipe.ingest(train)
    pipe.query(test)
    counters = pipe.metrics()
    query_ops = int(counters.get("query_ops", 0))
    ingest_ops = int(counters.get("ingest_ops", 0))
    index_ops = int(counters.get("index_ops", 0))
    size = len(pipe.snapshot())
    cached = len(pipe.cache.entries())
    gaps = consistency_gaps(pipe)
    entries = pipe.index.entries()
    missing = [name for name in bapipe.report.FIELDS if name not in out["report"]]

    bad = malformed_rows(60)
    entries_before = pipe.index.entries()
    refused = pipe.ingest(bad)["rejected"]
    growth = pipe.index.entries() - entries_before
    if scale == "small":
        probe = bapipe.Pipeline()
        probe.ingest(train[:90] + bad[:30] + train[90:180] + bad[30:])
        ingest_ops = int(probe.metrics().get("ingest_ops", 0))

    shuffled = bapipe.run(list(reversed(train)), test, truth)
    stable = out["snapshot"] == shuffled["snapshot"]

    print("scale=%s rows=%d queries=%d" % (scale, rows, queries))
    print("  f1                current %.4f   floor %.4f   ok=%s" % (f1, profile["f1"], f1 >= profile["f1"]))
    print("  query_ops         current %-8d ceil %-6d ok=%s" % (query_ops, profile["query_ops"], query_ops <= profile["query_ops"]))
    print("  ingest_ops        current %-8d ceil %-6d ok=%s" % (ingest_ops, profile["ingest_ops"], ingest_ops <= profile["ingest_ops"]))
    print("  index_ops         current %-8d ceil %-6d ok=%s" % (index_ops, INDEX_OPS_MAX, index_ops <= INDEX_OPS_MAX))
    print("  snapshot_bytes    current %-8d ceil %-6d ok=%s" % (size, BYTES_MAX, size <= BYTES_MAX))
    print("  index_entries     current %-8d expect %-6d ok=%s" % (entries, INDEX_KEYS, entries == INDEX_KEYS))
    print("  cache_gaps        current %-8d ceil 0      ok=%s" % (gaps, gaps == 0 and cached > 0))
    print("  cached_entries    current %-8d ceil %-6d ok=%s" % (cached, CACHE_CAPACITY, 0 < cached <= CACHE_CAPACITY))
    print("  refused_rows      current %-8d need %-6d ok=%s" % (refused, len(bad), refused == len(bad)))
    print("  entries_growth    current %-8d need 0      ok=%s" % (growth, growth == 0))
    print("  order_stable      current %-8s need yes    ok=%s" % (stable, stable))
    print("  report_fields     current %-8d expect %-6d ok=%s" % (
        len(bapipe.report.FIELDS) - len(missing), len(bapipe.report.FIELDS), not missing))
    print("  report_complete   current %-8s need yes    ok=%s" % (not missing, not missing))
    print("  recall            current %.4f" % recall)
    print("  precision         current %.4f" % precision)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(PROFILES), default=None)
    args = parser.parse_args()
    for scale in ([args.scale] if args.scale else sorted(PROFILES)):
        run(scale)
        print()


if __name__ == "__main__":
    main()
