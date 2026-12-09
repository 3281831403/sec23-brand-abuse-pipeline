"""Reporting: fold decisions and counters into one summary mapping.

Contract
--------
``FIELDS``
    Every name :func:`build` is expected to carry: ingest, query, cache, index,
    quality and identity counters -- 22 columns in total.

``build(hits, truth=None, metrics=None, bytes_size=None) -> dict``
    ``truth`` maps ``iid`` to ``0``/``1``; ``metrics`` is the pipeline counter
    mapping.  The quality columns use the same confusion-table definition as
    ``tests/corpus.quality`` so the report reconciles with the external score.
    ``digest`` covers the decisions in ``iid`` order so two runs over the same
    rows agree no matter which order the rows arrived in.  When ``bytes_size``
    is given it is exposed as the extra operational ``bytes`` column.

``render(summary) -> str``
    One line per field, stable given the same mapping.
"""

from __future__ import annotations

import hashlib

FIELDS = (
    "rows_seen", "accepted", "rejected",
    "queries_seen", "queries_answered", "queries_rejected",
    "flagged", "true_positives", "false_positives", "false_negatives",
    "true_negatives", "recall", "precision", "f1",
    "ingest_ops", "index_ops", "query_ops",
    "cache_hits", "cache_misses", "index_probes",
    "entries", "digest",
)

_COUNTER_FIELDS = (
    "rows_seen", "accepted", "rejected",
    "queries_seen", "queries_answered", "queries_rejected",
    "ingest_ops", "index_ops", "query_ops",
    "cache_hits", "cache_misses", "index_probes",
    "entries",
)


def confusion(hits, truth=None):
    """Return ``(tp, fp, fn, tn)`` with the same convention as corpus.quality."""
    tp = fp = fn = tn = 0
    for hit in hits:
        wanted = 1 if truth is not None and truth.get(hit["iid"], 0) else 0
        flagged = 1 if hit.get("flag") else 0
        if flagged and wanted:
            tp += 1
        elif flagged:
            fp += 1
        elif wanted:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def quality_from_confusion(tp, fp, fn, tn):
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 0.0 if recall + precision == 0.0 else 2.0 * recall * precision / (recall + precision)
    return recall, precision, f1


def digest_of(hits):
    """SHA-256 over ``iid:flag`` pairs ordered by identifier."""
    ordered = sorted(hits, key=lambda hit: str(hit.get("iid")))
    payload = "|".join("%s:%d" % (hit["iid"], 1 if hit.get("flag") else 0)
                       for hit in ordered)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build(hits, truth=None, metrics=None, bytes_size=None):
    """Build the operational summary for ``hits``."""
    metrics = metrics or {}
    hits = list(hits)
    tp, fp, fn, tn = confusion(hits, truth)
    recall, precision, f1 = quality_from_confusion(tp, fp, fn, tn)
    flagged = sum(1 for hit in hits if hit.get("flag"))

    summary = {name: int(metrics.get(name, 0) or 0) for name in _COUNTER_FIELDS}
    summary.update({
        "flagged": flagged,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "digest": digest_of(hits),
    })
    if bytes_size is not None:
        summary["bytes"] = int(bytes_size)
    # Guarantee the full public column set even if a counter was never bumped.
    for name in FIELDS:
        summary.setdefault(name, 0)
    return summary


def render(summary):
    """Render a summary as text."""
    return "\n".join("%s=%s" % (name, summary.get(name)) for name in sorted(summary))
