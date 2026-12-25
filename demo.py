"""CPU-only example with invented data and no external requests."""
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile

from remed import capture, maintain, schema_sql, write_history


def create(path, statements):
    with closing(sqlite3.connect(path)) as db:
        db.executescript(statements)


def demo(root):
    before, after = root / "old.sqlite", root / "now.sqlite"
    schema = "CREATE TABLE orders(id INTEGER PRIMARY KEY, cost REAL, kind TEXT);"
    create(before, schema + """
        INSERT INTO orders VALUES (1,3,'sale'),(2,7,'sale'),(3,11,'return');
    """)
    create(after, schema + """
        INSERT INTO orders VALUES (1,300,'sale'),(2,700,'sale'),
                                  (3,1100,'return'),(4,1500,'return');
    """)
    sqls = {"sum": "SELECT SUM(cost) FROM orders",
            "max": "SELECT MAX(cost) FROM orders",
            "avg": "SELECT AVG(cost) FROM orders WHERE kind='return'"}
    bank = write_history(capture(before), sqls)
    pool, audit = maintain(bank, capture(after), schema_sql(after))
    with closing(sqlite3.connect(before)) as old, closing(sqlite3.connect(after)) as now:
        recorded = old.execute(sqls["avg"]).fetchone()[0]
        stale = now.execute(sqls["avg"]).fetchone()[0]
        maintained = now.execute(pool["avg"]).fetchone()[0]
    assert (recorded, stale, maintained) == (11, 1300, 13)
    trace = next(t for t in audit["trace"]["avg"]["trace"] if t.get("field") == "cost")
    assert trace["reason"] == "agreed" and len(trace["donors"]) == 2
    print("Historical average in dollars:", recorded)
    print("Stale result in cents:", stale)
    print("Maintained average in dollars, including the new return:", maintained)
    print(pool["avg"])
    return pool


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        demo(Path(tmp))
