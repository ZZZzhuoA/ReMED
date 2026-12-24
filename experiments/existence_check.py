"""Existence-check baseline for memory validation.

A memory item is flagged when its SQL no longer compiles against the current
database, the analogue of verifying that cited code locations still exist.
Kept independent of the migrations package by design.
"""

import re
import sqlite3


MISSING = re.compile(r"no such (table|column)|ambiguous column", re.I)


def check(db, sql):
    """Return (flagged, reason) for one memory item's SQL on the current database."""
    try:
        db.execute("EXPLAIN " + sql).fetchone()
    except sqlite3.Error as exc:
        message = str(exc)
        return True, message if MISSING.search(message) else f"other: {message}"
    return False, None
