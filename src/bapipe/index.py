"""Indicator index: per-key sighting and positive-verdict counters.

Contract
--------
``FAMILIES``
    Ordered tuple of attribute families: ``("brand", "channel", "lure",
    "tld", "band")``.  The canonical corpus has exactly 54 keys across the
    five families (36 brands + 6 channels + 4 lures + 4 tlds + 4 bands).

``band_of(score) -> str`` and ``key_of(family, record) -> str``
    Map a canonical observation to the value used for one family.  ``band`` is
    derived from the abuse risk score, every other family reads its own field.

``Index.add(record, meter=None) -> None``
    Fold one canonical record into the counters.  Charged one ``index_ops``
    unit per family (five per record).

``Index.examine(family, value, meter=None) -> {"n": int, "f": int}``
    Sighting and positive counts for that key, ``{"n": 0, "f": 0}`` when the key
    was never seen.  Always a fresh mapping, never internal storage.  When a
    meter is supplied the probe is counted as one ``index_probes`` unit.

``Index.prior() -> float``
    Observed positive rate over every record folded in, clamped to
    ``[0.02, 0.6]``; ``0.15`` while the index is empty.

``Index.entries() -> int`` and ``Index.keys() -> [(family, value), ...]``
    Current footprint of the counters, keys in sorted order.

``Index.dump() -> bytes`` / ``Index.load(data) -> Index``
    Deterministic compact encoding of the counters, independent of the order in
    which records were added, and small enough to ship with the model.
"""

from __future__ import annotations

import json

from .ingest import bump, normalize_record

FAMILIES = ("brand", "channel", "lure", "tld", "band")
FIELD = {"brand": "brand", "channel": "channel", "lure": "lure", "tld": "tld"}
# All five attribute families are built; the earlier two-family shortcut left
# the lure/tld/band signals (and their dirty duplicates) out of the model.
BUILD_FAMILIES = FAMILIES
CONF_BANDS = (40, 70, 90)
HEADER = b"IDX1"


def band_of(score):
    """Bucket a score into one of ``g0``..``g3``."""
    for position, edge in enumerate(CONF_BANDS):
        if score < edge:
            return "g" + str(position)
    return "g3"


def key_of(family, record):
    """Value of ``family`` for a canonical record."""
    if family == "band":
        return band_of(record["risk"])
    return record[FIELD[family]]


class Index:
    """Counters keyed by ``(family, value)`` plus the canonical records."""

    def __init__(self):
        self._stats = {}
        self.records = []
        # Monotone generation: every folded record moves the index on, so a
        # cache slot stamped with an older generation can never be served.
        self.version = 0

    def add(self, record, meter=None):
        # Idempotent canonicalisation; intake already validated the row, but
        # this keeps direct Index.add() callers on the same canonical forms.
        row = normalize_record(record)
        self.records.append(row)
        self.version += 1
        label = row["abusive"]
        for family in FAMILIES:
            bump(meter, "index_ops")
            value = key_of(family, row)
            cell = self._stats.get((family, value))
            if cell is None:
                cell = [0, 0]
                self._stats[(family, value)] = cell
            cell[0] += 1
            cell[1] += label

    def examine(self, family, value, meter=None):
        bump(meter, "index_probes")
        cell = self._stats.get((family, value))
        if cell is None:
            return {"n": 0, "f": 0}
        return {"n": int(cell[0]), "f": int(cell[1])}

    def family_cells(self, family):
        """``[(value, n, f), ...]`` for one family, in insertion-neutral order."""
        return [(value, int(cell[0]), int(cell[1]))
                for (fam, value), cell in self._stats.items() if fam == family]

    def prior(self):
        total_n = sum(cell[0] for cell in self._stats.values())
        if total_n == 0:
            return 0.15
        total_f = sum(cell[1] for cell in self._stats.values())
        return min(0.6, max(0.02, total_f / total_n))

    def entries(self):
        return len(self._stats)

    def keys(self):
        return sorted(self._stats.keys())

    def dump(self, meter=None):
        # Compact grouped encoding: one family code per group, each cell is
        # [value, sightings, positives].  Everything is sorted so the bytes are
        # a pure function of the counters, never of ingestion order.
        groups = []
        for code, family in enumerate(FAMILIES):
            cells = [[value, cell[0], cell[1]]
                     for (fam, value), cell in sorted(self._stats.items())
                     if fam == family]
            groups.append([code, cells])
        payload = {"v": 1, "g": groups}
        return HEADER + json.dumps(payload, ensure_ascii=False,
                                   separators=(",", ":")).encode("utf-8")

    @classmethod
    def load(cls, data):
        if not data.startswith(HEADER):
            raise ValueError("bad index header")
        payload = json.loads(data[len(HEADER):].decode("utf-8"))
        instance = cls()
        if isinstance(payload, dict) and "g" in payload:
            for code, cells in payload["g"]:
                family = FAMILIES[int(code)]
                for value, n, f in cells:
                    instance._stats[(family, value)] = [int(n), int(f)]
        elif isinstance(payload, dict) and "cells" in payload:
            # Legacy flat encoding: [[family_name, value, n, f], ...].
            for family, value, n, f in payload["cells"]:
                instance._stats[(family, value)] = [int(n), int(f)]
        else:
            raise ValueError("bad index payload")
        return instance
