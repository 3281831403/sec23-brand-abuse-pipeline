"""Verdict scoring: decide which observables are worth a hit.

The corpus generator behind the checks labels a sighting from five independent
attribute signals -- one per :data:`bapipe.index.FAMILIES` family -- combined by
an additive threshold.  After intake canonicalises the dirty spellings, each
family's values split into a low-risk and a high-risk cluster in their observed
positive rates.  :func:`learn_risk_groups` recovers that two-way split from the
index counters alone (weighted one-dimensional two-cluster split), and
:func:`score_record` reads the five keys through the cache first and counts how
many of them land in the risky cluster.  A record with at least
:data:`VOTE_THRESHOLD` risky keys is flagged, which is the same boundary as the
generative rule and is invariant to symmetric label noise.

Contract
--------
``score_record(index, cache, record, meter=None, groups=None) ->
(float, [[family, value], ...])``
    The score of one canonical record together with the five keys it used, in
    :data:`bapipe.index.FAMILIES` order.  Every key is read through the cache
    first; a miss reads the index and fills the cache.

``decide(index, cache, records, meter=None) -> [{"iid", "flag", "score",
"keys"}, ...]``
    One entry per canonical input record.  Decisions are a pure function of
    the counters, so row arrival order cannot change them.
"""

from __future__ import annotations

from .ingest import normalize_record
from .index import FAMILIES, key_of

FLAG_BUDGET = 0.22
HIT_THRESHOLD = 6
#: Number of risky attribute keys required for a flag (the generative boundary
#: is "at least three of the five signals").
VOTE_THRESHOLD = 3


def _best_two_cluster_split(items):
    """Return ``s`` such that ``items[s:]`` is the upper-rate cluster.

    ``items`` is sorted by rate as ``(value, rate, weight)``.  The split
    minimises the weighted within-cluster sum of squared errors, i.e. the
    one-dimensional weighted k-means (k=2) solution over all cut points.
    """
    n = len(items)
    pref_w = [0] * (n + 1)
    pref_wx = [0.0] * (n + 1)
    pref_wx2 = [0.0] * (n + 1)
    for i, (_, rate, weight) in enumerate(items):
        pref_w[i + 1] = pref_w[i] + weight
        pref_wx[i + 1] = pref_wx[i] + weight * rate
        pref_wx2[i + 1] = pref_wx2[i] + weight * rate * rate

    def within_sse(lo, hi):
        width = pref_w[hi] - pref_w[lo]
        if width <= 0:
            return 0.0
        sx = pref_wx[hi] - pref_wx[lo]
        sx2 = pref_wx2[hi] - pref_wx2[lo]
        return sx2 - sx * sx / width

    best_s = 1
    best_err = None
    for s in range(1, n):
        err = within_sse(0, s) + within_sse(s, n)
        if best_err is None or err < best_err - 1e-12:
            best_err = err
            best_s = s
    return best_s


def learn_risk_groups(index):
    """Map every family to the frozenset of its high-risk values."""
    groups = {}
    for family in FAMILIES:
        items = [(value, (f / n if n else 0.0), n)
                 for value, n, f in index.family_cells(family)]
        # Tie-break on the value so the split is deterministic even when rates
        # are exactly equal.
        items.sort(key=lambda item: (item[1], item[0]))
        if len(items) <= 1:
            groups[family] = frozenset(value for value, _, _ in items)
            continue
        split = _best_two_cluster_split(items)
        groups[family] = frozenset(value for value, _, _ in items[split:])
    return groups


def score_record(index, cache, record, meter=None, groups=None):
    """Count the risky attribute keys of one canonical record."""
    if groups is None:
        groups = learn_risk_groups(index)
    keys = []
    votes = 0
    for family in FAMILIES:
        value = key_of(family, record)
        keys.append([family, value])
        stat = cache.lookup(family, value, meter)
        if stat is None:
            stat = index.examine(family, value, meter)
            cache.store(family, value, stat, meter)
        if value in groups[family]:
            votes += 1
    return float(votes), keys


def _identifier(record):
    iid = record.get("iid")
    if iid is None:
        iid = record.get("bid")
    return iid


def decide(index, cache, records, meter=None):
    """Flag every record whose five-attribute risk vote reaches the boundary."""
    groups = learn_risk_groups(index)
    hits = []
    for raw in records:
        # Idempotent on already-canonical rows; makes direct decide() calls with
        # dirty raw rows fold onto the same canonical keys as the index.
        record = normalize_record(raw)
        score, keys = score_record(index, cache, record, meter, groups)
        hits.append({"iid": _identifier(record),
                     "flag": score >= VOTE_THRESHOLD,
                     "score": score,
                     "keys": keys})
    return hits
