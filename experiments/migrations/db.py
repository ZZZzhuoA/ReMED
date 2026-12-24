"""SQLite helpers shared by the migration operators and the event builder."""

from contextlib import closing
import re
import sqlite3
import time


ROW_LIMIT = 100_000
READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


class NotApplicable(Exception):
    """The operator cannot be applied to this target."""


def connect(path, *, readonly=True):
    uri = path.resolve().as_uri() + ("?mode=ro" if readonly else "")
    return sqlite3.connect(uri, uri=True, cached_statements=0)


def copy_database(source, dest):
    with closing(connect(source)) as src, closing(sqlite3.connect(dest)) as dst:
        src.backup(dst)


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def snake(name):
    name = re.sub(r"[^0-9A-Za-z]+", "_", name)
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return name.strip("_").lower()


def run(db, sql, timeout=30):
    """Execute one read-only query. Return rows, column reads and an error message."""
    reads = set()
    deadline = time.monotonic() + timeout

    def authorize(action, arg1, arg2, *_):
        if action not in READ_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ:
            reads.add(((arg1 or "").casefold(), (arg2 or "").casefold()))
        return sqlite3.SQLITE_OK

    db.set_authorizer(authorize)
    db.set_progress_handler(lambda: time.monotonic() >= deadline, 10_000)
    try:
        rows = db.execute(sql).fetchmany(ROW_LIMIT + 1)
        if len(rows) > ROW_LIMIT:
            return None, reads, f"result exceeds {ROW_LIMIT} rows"
        return rows, reads, None
    except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as exc:
        message = str(exc)
        return None, reads, "timeout" if message == "interrupted" else message
    finally:
        db.set_authorizer(None)
        db.set_progress_handler(None, 0)


def compile_error(db, sql):
    """Prepare a query without running it. Return the SQLite error, if any."""
    try:
        db.execute("EXPLAIN " + sql).fetchone()
        return None
    except sqlite3.Error as exc:
        return str(exc)


def tables(db):
    return [row[0] for row in db.execute(
        "SELECT name FROM sqlite_schema WHERE type = 'table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name")]


def columns(db, table):
    return [{"name": row[1], "type": row[2], "pk": bool(row[5])}
            for row in db.execute("SELECT * FROM pragma_table_xinfo(?)", (table,))]


def incoming_foreign_keys(db):
    """Map a parent table to (child table, child column, parent column) triples."""
    found = {}
    for child in tables(db):
        for row in db.execute("SELECT * FROM pragma_foreign_key_list(?)", (child,)):
            parent, child_column, parent_column = row[2], row[3], row[4]
            found.setdefault(parent.casefold(), []).append((child, child_column, parent_column))
    return found


def single_foreign_keys(db, table):
    """(child column, parent table, parent column or None) for one-column foreign keys."""
    rows = list(db.execute("SELECT * FROM pragma_foreign_key_list(?)", (table,)))
    sizes = {}
    for row in rows:
        sizes[row[0]] = sizes.get(row[0], 0) + 1
    return [(row[3], row[2], row[4]) for row in rows if sizes[row[0]] == 1]


def unique_columns(db, table):
    """Columns that are unique on their own: a one-column primary key or unique index."""
    found = {c["name"].casefold() for c in columns(db, table) if c["pk"]} \
        if sum(c["pk"] for c in columns(db, table)) == 1 else set()
    for index in db.execute("SELECT name, \"unique\" FROM pragma_index_list(?)", (table,)):
        names = [row[0] for row in db.execute("SELECT name FROM pragma_index_info(?)", (index[0],))]
        if index[1] and len(names) == 1 and names[0]:
            found.add(names[0].casefold())
    return found


def primary_key(db, table):
    keys = [c["name"] for c in columns(db, table) if c["pk"]]
    return keys[0] if len(keys) == 1 else None


def foreign_key_columns(db, table):
    keys = {row[3].casefold() for row in db.execute(
        "SELECT * FROM pragma_foreign_key_list(?)", (table,))}
    for children in incoming_foreign_keys(db).get(table.casefold(), []):
        if children[2]:
            keys.add(children[2].casefold())
    return keys


def indexed_columns(db, table):
    found = set()
    for index in db.execute("SELECT name FROM pragma_index_list(?)", (table,)):
        for row in db.execute("SELECT name FROM pragma_index_info(?)", (index[0],)):
            if row[0]:
                found.add(row[0].casefold())
    return found


def without_rowid(db, table):
    sql = db.execute("SELECT sql FROM sqlite_schema WHERE name = ?", (table,)).fetchone()[0] or ""
    return "without rowid" in sql.lower()
