#!/usr/bin/env python3
"""Per-item decision log for the Track 3 judged run.

One CSV row per item: item, decision, confidence, seen_at, timestamp.
  seen_at   = when the item first appeared in the survey (UTC, ISO 8601, ms); empty if unknown.
  timestamp = when the decision was logged (UTC, ISO 8601, ms).
  As a module:  from sort_log import SortLog; log = SortLog(); log.record(1, "reject", 0.87, seen_at=t0)
  From a shell: python3 sort_log.py 1 reject 0.87 --seen-at 2026-11-14T15:02:11.250+00:00
"""
import argparse
import csv
import os
from datetime import datetime, timezone

DECISIONS = ("box", "reject", "hold")
FIELDS = ("item", "decision", "confidence", "seen_at", "timestamp")
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sort_log.csv")


def _iso(t):
    """Accept a datetime or an already-formatted string; return ISO 8601 with ms."""
    if t is None:
        return ""
    if isinstance(t, datetime):
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return t.isoformat(timespec="milliseconds")
    return str(t)


class SortLog:
    def __init__(self, path=DEFAULT_PATH):
        self.path = path
        new_file = not os.path.exists(path) or os.path.getsize(path) == 0
        self._f = open(path, "a", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        if new_file:
            self._w.writeheader()
            self._flush()

    def record(self, item, decision, confidence, seen_at=None, timestamp=None):
        """Append one row and fsync it, so a crash mid-run never loses a logged item."""
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}, got {decision!r}")
        row = {
            "item": int(item),
            "decision": decision,
            "confidence": f"{float(confidence):.4f}",
            "seen_at": _iso(seen_at),
            "timestamp": _iso(timestamp or datetime.now(timezone.utc)),
        }
        self._w.writerow(row)
        self._flush()
        return row

    def _flush(self):
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    p = argparse.ArgumentParser(description="Append one item decision to the sort log.")
    p.add_argument("item", type=int)
    p.add_argument("decision", choices=DECISIONS)
    p.add_argument("confidence", type=float)
    p.add_argument("--seen-at", default=None, help="ISO 8601 time the item was first seen")
    p.add_argument("--path", default=DEFAULT_PATH)
    a = p.parse_args()
    with SortLog(a.path) as log:
        print(log.record(a.item, a.decision, a.confidence, seen_at=a.seen_at))


if __name__ == "__main__":
    main()
