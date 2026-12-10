"""Intake: turn raw brand sighting rows into canonical observations.

Contract
--------
``SCHEMA``
    The canonical key tuple, in order: ``bid`` (str), ``observed`` (int
    seconds), ``brand`` (str, lower case brand token), ``channel`` (str, lower
    case code), ``lure`` (str, lower case code), ``tld`` (str, lower case
    code), ``risk`` (int 0..100), ``abusive`` (int 0/1).  ``CHANNELS``,
    ``LURES`` and ``TLDS`` are the accepted code sets.

``normalize_record(raw, meter=None) -> dict``
    Returns a fresh mapping with exactly the keys in :data:`SCHEMA`, every value
    in canonical form (strings stripped and code fields lower-cased, numeric
    fields range-checked).  Raises :class:`Rejected` for anything that is not a
    well formed observation.

``ingest_batch(rows, meter=None) -> {"accepted": [record, ...],
"rejected": [{"index": int, "reason": str}, ...]}``
    Normalises every row once.  A row whose ``bid`` already appeared earlier
    in the same batch is refused as ``duplicate:bid``.

The meter charges one ``ingest_ops`` unit per schema field inspected, so the
intake book stays proportional to the number of rows actually processed and
never double-counts a row.
"""

from __future__ import annotations

SCHEMA = ("bid", "observed", "brand", "channel", "lure", "tld", "risk", "abusive")
CHANNELS = frozenset({"search", "social", "marketplace", "app", "email", "display"})
LURES = frozenset({"phish", "typosquat", "lookalike", "hijack"})
TLDS = frozenset({"com", "net", "xyz", "top"})
CODE_SETS = {"channel": CHANNELS, "lure": LURES, "tld": TLDS}
STRING_FIELDS = ("bid", "brand", "channel", "lure", "tld")
INT_FIELDS = ("observed", "risk", "abusive")
MAX_SCORE = 100
MAX_TIME = 4_102_444_800
MAX_STRING_LEN = 64


class Rejected(ValueError):
    """Raised when a raw row cannot be turned into a canonical observation."""


def bump(meter, key, n=1):
    """Add ``n`` to ``meter[key]`` when a meter is supplied."""
    if meter is not None:
        meter[key] = meter.get(key, 0) + n


def normalize_record(raw, meter=None):
    """Check the shape of one raw row and copy its fields through canonically."""
    if not isinstance(raw, dict):
        bump(meter, "ingest_ops", len(SCHEMA))
        raise Rejected("not-a-mapping")
    out = {}
    for name in SCHEMA:
        # One intake action per field inspected, including the field that fails.
        bump(meter, "ingest_ops")
        if name not in raw:
            raise Rejected("missing:" + name)
        value = raw[name]
        if name in INT_FIELDS:
            # bool is a subclass of int; a flag column must be a real 0/1 int.
            if isinstance(value, bool) or not isinstance(value, int):
                raise Rejected("bad:" + name)
            if name == "observed" and not (0 < value <= MAX_TIME):
                raise Rejected("bad:" + name)
            if name == "risk" and not (0 <= value <= MAX_SCORE):
                raise Rejected("bad:" + name)
            if name == "abusive" and value not in (0, 1):
                raise Rejected("bad:" + name)
        else:
            if not isinstance(value, str):
                raise Rejected("bad:" + name)
            value = value.strip()
            if not value or len(value) > MAX_STRING_LEN:
                raise Rejected("bad:" + name)
            if name in CODE_SETS:
                value = value.lower()
                if value not in CODE_SETS[name]:
                    raise Rejected("bad:" + name)
            elif name == "brand":
                # Brand tokens are compared case/whitespace-insensitively so the
                # dirty spellings ("BRAND07", " Brand07 ") fold into one key.
                value = value.lower()
        out[name] = value
    return out


def ingest_batch(rows, meter=None):
    """Normalise a batch of raw rows, keeping the ones that parse."""
    accepted = []
    rejected = []
    seen_bids = set()
    for position, raw in enumerate(rows):
        try:
            record = normalize_record(raw, meter)
        except Rejected as exc:
            rejected.append({"index": position, "reason": str(exc)})
            continue
        if record["bid"] in seen_bids:
            rejected.append({"index": position, "reason": "duplicate:bid"})
            continue
        seen_bids.add(record["bid"])
        accepted.append(record)
    return {"accepted": accepted, "rejected": rejected}
