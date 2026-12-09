"""Deterministic brand sighting rows corpus used by the public checks.

The corpus is generated from a seed only, so every check that names the same
seed and sizes sees exactly the same rows.
"""

import random

CHANNELS = ("search", "social", "marketplace", "app", "email", "display")
LURES = ("phish", "typosquat", "lookalike", "hijack")
TLDS = ("com", "net", "xyz", "top")
WATCH2 = frozenset({"search", "marketplace"})
SEVERE3 = frozenset({"phish", "typosquat"})
RISKY4 = frozenset({"xyz", "top"})
BAND_EDGES = (40, 70, 90)
SCORES = (12, 33, 55, 78, 93, 99)
VALUES = ("brand00", "brand01", "brand02", "brand03", "brand04", "brand05", "brand06", "brand07", "brand08", "brand09", "brand10", "brand11", "brand12", "brand13", "brand14", "brand15", "brand16", "brand17", "brand18", "brand19", "brand20", "brand21", "brand22", "brand23", "brand24", "brand25", "brand26", "brand27", "brand28", "brand29", "brand30", "brand31", "brand32", "brand33", "brand34", "brand35")


def band_of(score):
    for position, edge in enumerate(BAND_EDGES):
        if score < edge:
            return "g" + str(position)
    return "g3"


def _row(rnd, position, values, watched, dirty, noise):
    value = values[position % len(values)]
    second = rnd.choice(CHANNELS)
    third = rnd.choice(LURES)
    fourth = rnd.choice(TLDS)
    score = rnd.choice(SCORES)
    points = (
        int(second in WATCH2)
        + int(third in SEVERE3)
        + int(fourth in RISKY4)
        + int(band_of(score) == "g3")
        + int(watched[value])
    )
    label = 1 if points >= 3 else 0
    if rnd.random() < noise:
        label ^= 1
    value_raw = value.upper() if rnd.random() < dirty else value
    second_raw = " " + second.upper() + " " if rnd.random() < dirty else second
    third_raw = third.lower() if rnd.random() < dirty else third
    fourth_raw = fourth.upper() if rnd.random() < dirty else fourth
    return {
        "bid": "%s%05d" % ("b", position),
        "observed": 1_700_000_000 + position,
        "brand": value_raw,
        "channel": second_raw,
        "lure": third_raw,
        "tld": fourth_raw,
        "risk": score,
        "abusive": label,
    }


def make_corpus(seed, rows, queries, dirty=0.3, noise=0.03, focus=None):
    """Return ``(training_rows, query_rows)`` for one seed.

    ``focus`` limits the query rows to the first ``focus`` tokens, which
    produces a warm, repetitive query stream.
    """
    rnd = random.Random(seed)
    values = VALUES
    watched = {value: position % 4 == 0 for position, value in enumerate(values)}
    train = [_row(rnd, position, values, watched, dirty, noise) for position in range(rows)]
    query_values = values[:focus] if focus else values
    test = [_row(rnd, position + rows, query_values, watched, dirty, noise)
            for position in range(queries)]
    return train, test


def truth_of(rows):
    return {row["bid"]: row["abusive"] for row in rows}


def quality(decisions, truth):
    """Return ``(recall, precision, f1)`` of the flag column."""
    tp = fp = fn = 0
    for hit in decisions:
        wanted = truth.get(hit["iid"], 0)
        if hit["flag"] and wanted:
            tp += 1
        elif hit["flag"]:
            fp += 1
        elif wanted:
            fn += 1
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 0.0 if recall + precision == 0.0 else 2.0 * recall * precision / (recall + precision)
    return recall, precision, f1


def malformed_rows(count, seed=9001):
    """Rows that a strict reader must refuse."""
    out = []
    for position in range(count):
        kind = position % 6
        row = {
            "bid": "m%05d" % position,
            "observed": 1_700_000_000 + position,
            "brand": "i%03d" % (position % 20),
            "channel": "search",
            "lure": "phish",
            "tld": "com",
            "risk": 88,
            "abusive": 1,
        }
        if kind == 0:
            del row["brand"]
        elif kind == 1:
            row["lure"] = "spam"
        elif kind == 2:
            row["risk"] = -5
        elif kind == 3:
            row["abusive"] = "yes"
        elif kind == 4:
            row["tld"] = "ru"
        else:
            row["observed"] = 0
        out.append(row)
    return out
