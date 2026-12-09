"""Pipeline: the entry point that wires intake, index, cache, query, report.

Contract
--------
``Pipeline(cache_capacity=64)``
    Empty model.

``Pipeline.ingest(rows) -> {"accepted": int, "rejected": int}``
    Normalises a batch once and folds only the accepted observations into the
    index.  Malformed rows are counted as rejected and leave no state behind.

``Pipeline.query(rows) -> [hit, ...]``
    Normalises the query rows, drops the malformed ones (counted as
    ``queries_rejected``) and returns one decision per accepted query.

``Pipeline.snapshot() -> bytes``
    One deterministic byte string for the whole model state (the compact index
    package; the staging cache is transient and kept as a separate book).

``Pipeline.metrics() -> dict``
    Counter mapping, including the current number of index entries.

``Pipeline.report(truth=None) -> dict``
    :func:`bapipe.report.build` over the last decisions, plus ``bytes``.

``run(rows, queries, truth=None) -> {"decisions", "report", "snapshot",
"bytes"}``
    One-shot helper used by the checks and by ``tools/bench.py``.
"""

from __future__ import annotations

from . import cache as cache_module
from . import index as index_module
from . import ingest
from . import query as query_module
from . import report as report_module

HEADER = b"PIP1"


class Pipeline:
    """Model state for one corpus."""

    def __init__(self, cache_capacity=cache_module.DEFAULT_CAPACITY):
        self._index = index_module.Index()
        self._cache = cache_module.Cache(self._index, capacity=cache_capacity)
        self._meter = {}
        self._hits = []

    @property
    def index(self):
        return self._index

    @property
    def cache(self):
        return self._cache

    def ingest(self, rows):
        rows = list(rows)
        # Exactly one normalisation pass; only canonical accepted records reach
        # the index, so refused rows can never grow keys or the package.
        batch = ingest.ingest_batch(rows, self._meter)
        for record in batch["accepted"]:
            self._index.add(record, self._meter)
        ingest.bump(self._meter, "rows_seen", len(rows))
        ingest.bump(self._meter, "accepted", len(batch["accepted"]))
        ingest.bump(self._meter, "rejected", len(batch["rejected"]))
        return {"accepted": len(batch["accepted"]),
                "rejected": len(batch["rejected"])}

    def query(self, rows):
        rows = list(rows)
        canonical = []
        rejected = 0
        for raw in rows:
            try:
                canonical.append(ingest.normalize_record(raw))
            except ingest.Rejected:
                rejected += 1
        self._hits = query_module.decide(self._index, self._cache,
                                        canonical, self._meter)
        ingest.bump(self._meter, "queries_seen", len(rows))
        ingest.bump(self._meter, "queries_rejected", rejected)
        ingest.bump(self._meter, "queries_answered", len(self._hits))
        return self._hits

    def metrics(self):
        counters = dict(self._meter)
        counters["entries"] = self._index.entries()
        return counters

    def snapshot(self):
        # The stock package is the deterministic compact index encoding.
        return self._index.dump()

    def report(self, truth=None):
        return report_module.build(self._hits, truth, self.metrics(),
                                    bytes_size=len(self.snapshot()))


def run(rows, queries, truth=None):
    """Ingest a batch, answer the queries and summarise one run."""
    pipe = Pipeline()
    pipe.ingest(rows)
    hits = pipe.query(queries)
    snapshot = pipe.snapshot()
    summary = report_module.build(hits, truth, pipe.metrics(),
                                  bytes_size=len(snapshot))
    return {"decisions": hits, "report": summary,
            "snapshot": snapshot, "bytes": len(snapshot)}
