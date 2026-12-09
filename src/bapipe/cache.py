"""Read-through store for index counters.

Contract
--------
``Cache(index, capacity=64)``
    Bounded least-recently-used store in front of the index it is bound to.  A
    stored entry is only valid while the index has not moved on; once the index
    grows (its ``version`` changes), the older entries must not be served again.
    Capacity is clamped to at least one resident, so ``capacity=0`` or ``1``
    still keeps exactly one entry after a warm-up.

``lookup(family, value, meter=None) -> {"n": int, "f": int} | None``
    Cached counters, or ``None`` when the entry is absent or no longer current.
    One ``query_ops`` unit per call plus ``cache_hits`` / ``cache_misses``.

``store(family, value, stat, meter=None) -> None``
    Puts a private copy of ``stat`` under ``(family, value)`` and drops the
    least recently used resident once the store is over capacity.

``peek(family, value) -> dict | None``
    Reads without touching counters, recency or metrics.

``entries() -> [(family, value, n, f), ...]``
    Current residents in sorted key order, so the listing does not depend on the
    order in which keys were read.

``dump() -> bytes``
    Deterministic encoding of the residents in that same order.
"""

from __future__ import annotations

import json

from .ingest import bump

DEFAULT_CAPACITY = 64
HEADER = b"CHX1"


class Cache:
    """Front store of per-key counters with generation-aware LRU eviction."""

    def __init__(self, index, capacity=DEFAULT_CAPACITY):
        self._index = index
        self._capacity = max(1, int(capacity))
        # key (family, value) -> {"stat": {"n","f"}, "version": int, "tick": int}
        self._items = {}
        self._clock = 0

    def _current_version(self):
        return int(getattr(self._index, "version", 0))

    def lookup(self, family, value, meter=None):
        bump(meter, "query_ops")
        key = (family, value)
        slot = self._items.get(key)
        if slot is None or slot["version"] != self._current_version():
            bump(meter, "cache_misses")
            return None
        self._clock += 1
        slot["tick"] = self._clock
        bump(meter, "cache_hits")
        # Never hand out the internal mapping; callers may read freely.
        return {"n": int(slot["stat"]["n"]), "f": int(slot["stat"]["f"])}

    def store(self, family, value, stat, meter=None):
        key = (family, value)
        self._clock += 1
        snapshot = {"n": int(stat["n"]), "f": int(stat["f"])}
        if key in self._items:
            slot = self._items[key]
            slot["stat"] = snapshot
            slot["version"] = self._current_version()
            slot["tick"] = self._clock
        else:
            self._items[key] = {"stat": snapshot,
                                "version": self._current_version(),
                                "tick": self._clock}
        self._evict()

    def _evict(self):
        while len(self._items) > self._capacity:
            oldest = min(self._items, key=lambda key: self._items[key]["tick"])
            del self._items[oldest]

    def peek(self, family, value):
        slot = self._items.get((family, value))
        if slot is None:
            return None
        return {"n": int(slot["stat"]["n"]), "f": int(slot["stat"]["f"])}

    def clear(self):
        self._items.clear()

    def __len__(self):
        return len(self._items)

    def entries(self):
        return sorted(
            ((family, value, slot["stat"]["n"], slot["stat"]["f"])
             for (family, value), slot in self._items.items()),
            key=lambda row: (row[0], row[1]),
        )

    def dump(self, meter=None):
        payload = [list(row) for row in self.entries()]
        return HEADER + json.dumps(payload, separators=(",", ":")).encode("utf-8")
