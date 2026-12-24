"""Single-change migration operators grounded in the database refactoring catalog.

Each operator picks targets in one BIRD database, applies the change to fresh
snapshot copies and maps original reference SQL onto the after snapshot.
"""

from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
import re
import sqlite3

from sqlglot import exp

from sql_utils import TOKEN
from migrations import rewrite
from migrations.db import (NotApplicable, columns, foreign_key_columns, incoming_foreign_keys,
                           indexed_columns, primary_key, quote, single_foreign_keys, snake,
                           tables, unique_columns, without_rowid)


DATE_GLOB = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]"
DATETIME_GLOB = DATE_GLOB + " [0-9][0-9]:[0-9][0-9]:[0-9][0-9]*"
TOMBSTONE = "abs((rowid * 2654435761) % 1000003) % 10 = 0"
NEW_ENTRY = "abs((rowid * 2654435761) % 1000003) % 8 = 0"
FLAG = "is_deleted"
LOADED, LOADED_VALUE = "loaded_at", "2026-01-01"
# (column name pattern, factor, unit after the change)
UNITS = ((re.compile(r"amount|price|(?<!mana)cost|balance|payment|salary|spent|remaining|budget|fee|"
                     r"income|revenue", re.I), 100, "cents, one hundredth of the previous unit"),
         (re.compile(r"_cm$", re.I), 10, "millimetres instead of centimetres"),
         (re.compile(r"_kg$", re.I), 1000, "grams instead of kilograms"))
ARCHIVE_MAX_ROWS = 200_000
MIN_COLLISIONS = 5


@dataclass
class Question:
    qid: int
    sql: str
    question: str
    evidence: str
    difficulty: str
    split: str
    rows: list | None
    reads: set
    error: str | None
    tables: set = field(default_factory=set)
    literals: set = field(default_factory=set)

    def touches_table(self, table):
        return table in self.tables or any(t == table for t, _ in self.reads)

    def touches_column(self, table, column):
        return (table, column) in self.reads


@dataclass
class Context:
    db_id: str
    path: object
    questions: list
    schema: dict
    min_coverage: int = 3

    def coverage(self, predicate):
        counts = Counter(q.split for q in self.questions if q.error is None and predicate(q))
        return counts["warmup"], counts["eval"]

    def enough(self, warmup, evaluation):
        return min(warmup, evaluation) >= self.min_coverage


def literal_values(sql):
    return {m[0][1:-1].replace("''", "'") for m in TOKEN.finditer(sql) if m[0].startswith("'")}


class Operator:
    key = ""
    name = ""
    category = ""
    ddl_visible = False
    data_visible = False
    preserves_semantics = True
    expected_stale = ""
    level = "column"
    changes_before = False
    # Snapshot whose answers the migrated gold must reproduce: "before", or "original"
    # when the before snapshot omits data that arrived after the change.
    reference = "before"
    # Override the run-wide minimum of affected questions per split and the cap on events
    # per database for operators whose targets are scarce in BIRD dev.
    min_coverage = None
    per_db = None

    def spec(self):
        return {"operator": self.key, "refactoring": self.name, "category": self.category,
                "ddl_visible": self.ddl_visible, "data_visible": self.data_visible,
                "preserves_semantics": self.preserves_semantics,
                "expected_stale": self.expected_stale}

    def candidates(self, ctx, db):
        """Return applicable targets, most covered first."""
        raise NotImplementedError

    def touches(self, question, target):
        if self.level == "table":
            return question.touches_table(target["table"])
        return question.touches_column(target["table"], target["column"])

    def migrate(self, target, before, after):
        """Change the snapshots in place. Return a catalog note for the after schema."""
        raise NotImplementedError

    def gold(self, sql, target, schema):
        """Yield (form, sql) candidates for the after snapshot, preferred first."""
        raise NotImplementedError

    def column_targets(self, ctx, db, accept):
        found = []
        for table in tables(db):
            for info in columns(db, table):
                key = table.casefold(), info["name"].casefold()
                if not ctx.enough(*ctx.coverage(lambda q: q.touches_column(*key))):
                    continue
                extra = accept(db, table, info)
                if extra is None:
                    continue
                predicate = extra.pop("_predicate", None)
                cover = ctx.coverage(predicate or (lambda q: q.touches_column(*key)))
                if ctx.enough(*cover):
                    found.append({"table": key[0], "column": key[1], "table_name": table,
                                  "column_name": info["name"], "coverage": cover, **extra})
        return sorted(found, key=lambda t: (-min(t["coverage"]), -sum(t["coverage"])))

    def table_targets(self, ctx, db, accept):
        found = []
        for table in tables(db):
            extra = accept(db, table)
            if extra is None:
                continue
            cover = ctx.coverage(lambda q: q.touches_table(table.casefold()))
            if ctx.enough(*cover):
                found.append({"table": table.casefold(), "table_name": table,
                              "coverage": cover, **extra})
        return sorted(found, key=lambda t: (-min(t["coverage"]), -sum(t["coverage"])))


def execute(path, *statements):
    with closing(sqlite3.connect(path)) as db, db:
        for statement in statements:
            if isinstance(statement, tuple):
                db.execute(*statement)
            else:
                db.execute(statement)


class RenameColumn(Operator):
    key, name, category = "S1", "Rename Column", "structural"
    ddl_visible, expected_stale = True, "execution_error"

    def candidates(self, ctx, db):
        def accept(db, table, info):
            if info["pk"] or info["name"].casefold() in foreign_key_columns(db, table):
                return None
            new = snake(info["name"])
            if new == info["name"].casefold():
                new = f"{snake(table)}_{new}"
            existing = {c["name"].casefold() for c in columns(db, table)}
            return None if new in existing else {"new_column": new}
        return self.column_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        execute(after, f"ALTER TABLE {quote(target['table_name'])} RENAME COLUMN "
                       f"{quote(target['column_name'])} TO {quote(target['new_column'])}")
        return (f"{target['table_name']}.{target['new_column']} was previously named "
                f"{target['column_name']}.")

    def gold(self, sql, target, schema):
        yield "rename", rewrite.rename_column(sql, target["table"], target["column"],
                                              target["new_column"], schema)


class RenameTable(Operator):
    key, name, category = "S2", "Rename Table", "structural"
    ddl_visible, expected_stale, level = True, "execution_error", "table"

    def candidates(self, ctx, db):
        names = {t.casefold() for t in tables(db)}

        def accept(db, table):
            new = "tbl_" + snake(table)
            return None if new in names else {"new_table": new}
        return self.table_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        execute(after, f"ALTER TABLE {quote(target['table_name'])} RENAME TO "
                       f"{quote(target['new_table'])}")
        return f"{target['new_table']} was previously named {target['table_name']}."

    def gold(self, sql, target, schema):
        yield "rename", rewrite.rename_table(sql, target["table"], target["new_table"])


class ApplyStandardCodes(Operator):
    key, name, category = "D1", "Apply Standard Codes", "data_quality"
    data_visible, expected_stale = True, "silent_error"

    def candidates(self, ctx, db):
        def accept(db, table, info):
            key = table.casefold(), info["name"].casefold()
            if info["pk"] or key[1] in foreign_key_columns(db, table):
                return None
            col, tab = quote(info["name"]), quote(table)
            kinds = {row[0] for row in db.execute(
                f"SELECT DISTINCT typeof({col}) FROM {tab} WHERE {col} IS NOT NULL")}
            if kinds != {"text"}:
                return None
            domain = [row[0] for row in db.execute(
                f"SELECT DISTINCT {col} FROM {tab} WHERE {col} IS NOT NULL LIMIT 16")]
            if not 2 <= len(domain) <= 15 or max(map(len, domain)) > 60:
                return None
            if iso_kind(db, table, info):
                return None
            folded = {value.casefold() for value in domain}
            prefix = snake(info["name"])[:12] or "code"
            codes = {value: f"{prefix}_{i:02d}" for i, value in enumerate(sorted(domain))}
            return {"codes": codes, "lookup_table": f"{snake(table)}_{prefix}_codes",
                    "_predicate": lambda q: q.touches_column(*key)
                    and any(v.casefold() in folded for v in q.literals)}
        return self.column_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        table, column = quote(target["table_name"]), quote(target["column_name"])
        lookup = quote(target["lookup_table"])
        cases = " ".join("WHEN ? THEN ?" for _ in target["codes"])
        params = [x for pair in target["codes"].items() for x in pair]
        execute(after,
                f"CREATE TABLE {lookup} (code TEXT PRIMARY KEY, label TEXT NOT NULL)",
                *[(f"INSERT INTO {lookup} VALUES (?, ?)", (code, label))
                  for label, code in target["codes"].items()],
                (f"UPDATE {table} SET {column} = CASE {column} {cases} END "
                 f"WHERE {column} IS NOT NULL", params))
        return (f"{target['table_name']}.{target['column_name']} stores codes; "
                f"{target['lookup_table']} maps code to label.")

    def gold(self, sql, target, schema):
        try:
            yield "natural", rewrite.replace_literals(sql, target["table"], target["column"],
                                                      target["codes"], schema)
        except rewrite.UnsupportedSQL:
            pass

        def decode(node):
            return exp.Case(ifs=[exp.If(this=node.copy().eq(exp.Literal.string(code)),
                                        true=exp.Literal.string(label))
                                 for label, code in target["codes"].items()])
        yield "inverse", rewrite.substitute_column(sql, target["table"], target["column"],
                                                   decode, schema)


def iso_kind(db, table, info):
    """'date' or 'datetime' when every non-null value is an ISO text timestamp."""
    col, tab = quote(info["name"]), quote(table)
    total, text = db.execute(
        f"SELECT COUNT({col}), SUM(typeof({col}) = 'text') FROM {tab}").fetchone()
    if not total or text != total:
        return None
    checks = (("date", f"{col} GLOB '{DATE_GLOB}' AND length({col}) = 10"),
              ("datetime", f"{col} GLOB '{DATETIME_GLOB}'"))
    for kind, condition in checks:
        bad = db.execute(f"SELECT 1 FROM {tab} WHERE {col} IS NOT NULL AND NOT ({condition}) "
                         "LIMIT 1").fetchone()
        if bad is None:
            return kind
    return None


def substr(node, start, length):
    return exp.Anonymous(this="substr", expressions=[
        node, exp.Literal.number(start), exp.Literal.number(length)])


class IntroduceCommonFormat(Operator):
    key, name, category = "D2", "Introduce Common Format", "data_quality"
    data_visible, expected_stale = True, "silent_error"

    def candidates(self, ctx, db):
        def accept(db, table, info):
            kind = iso_kind(db, table, info)
            return None if kind is None else {"kind": kind}
        return self.column_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        table, column = quote(target["table_name"]), quote(target["column_name"])
        if target["kind"] == "date":
            encode, note = f"replace({column}, '-', '')", "YYYYMMDD"
        else:
            encode, note = f"substr({column}, 1, 10) || 'T' || substr({column}, 12)", \
                "ISO 8601 with a 'T' separator"
        execute(after, f"UPDATE {table} SET {column} = {encode} WHERE {column} IS NOT NULL")
        return f"{target['table_name']}.{target['column_name']} uses the {note} format."

    def gold(self, sql, target, schema):
        def decode(node):
            text = exp.Cast(this=node, to=exp.DataType.build("TEXT"))
            if target["kind"] == "date":
                parts = [substr(text.copy(), s, n) for s, n in ((1, 4), (5, 2), (7, 2))]
                dash = exp.Literal.string("-")
                return exp.DPipe(this=exp.DPipe(this=exp.DPipe(
                    this=exp.DPipe(this=parts[0], expression=dash), expression=parts[1]),
                    expression=dash.copy()), expression=parts[2])
            return exp.Anonymous(this="replace", expressions=[
                node, exp.Literal.string("T"), exp.Literal.string(" ")])
        yield "inverse", rewrite.substitute_column(sql, target["table"], target["column"],
                                                   decode, schema)


class ApplyStandardType(Operator):
    key, name, category = "D3", "Apply Standard Type", "data_quality"
    data_visible, ddl_visible, expected_stale = True, True, "silent_error"

    def candidates(self, ctx, db):
        def accept(db, table, info):
            kind = iso_kind(db, table, info)
            if kind is None or info["pk"] or info["name"].casefold() in indexed_columns(db, table):
                return None
            col, tab = quote(info["name"]), quote(table)
            lossy = db.execute(f"SELECT 1 FROM {tab} WHERE {col} IS NOT NULL AND "
                               f"{kind}(strftime('%s', {col}), 'unixepoch') IS NOT {col} "
                               "LIMIT 1").fetchone()
            return None if lossy else {"kind": kind}
        return self.column_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        table, column = quote(target["table_name"]), quote(target["column_name"])
        temp = quote("__epoch_" + snake(target["column_name"]))
        try:
            execute(after,
                    f"ALTER TABLE {table} ADD COLUMN {temp} INTEGER",
                    f"UPDATE {table} SET {temp} = CAST(strftime('%s', {column}) AS INTEGER)",
                    f"ALTER TABLE {table} DROP COLUMN {column}",
                    f"ALTER TABLE {table} RENAME COLUMN {temp} TO {column}")
        except sqlite3.Error as exc:
            raise NotApplicable(str(exc)) from exc
        return (f"{target['table_name']}.{target['column_name']} is an INTEGER Unix "
                "timestamp in seconds (UTC).")

    def gold(self, sql, target, schema):
        def decode(node):
            return exp.Anonymous(this=target["kind"], expressions=[
                node, exp.Literal.string("unixepoch")])
        yield "inverse", rewrite.substitute_column(sql, target["table"], target["column"],
                                                   decode, schema)


class IntroduceSoftDelete(Operator):
    key, name, category = "R1", "Introduce Soft Delete", "referential_integrity"
    expected_stale, level, changes_before = "silent_error", "table", True

    def candidates(self, ctx, db):
        referenced = incoming_foreign_keys(db)

        def accept(db, table):
            names = {c["name"].casefold() for c in columns(db, table)}
            if table.casefold() in referenced or FLAG in names or without_rowid(db, table):
                return None
            total, gone = db.execute(f"SELECT COUNT(*), SUM({TOMBSTONE}) "
                                     f"FROM {quote(table)}").fetchone()
            return {"rows": total, "tombstoned": gone} if total and gone else None
        return self.table_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        table = quote(target["table_name"])
        execute(before, f"DELETE FROM {table} WHERE {TOMBSTONE}")
        execute(after,
                f"ALTER TABLE {table} ADD COLUMN {FLAG} INTEGER NOT NULL DEFAULT 0",
                f"UPDATE {table} SET {FLAG} = 1 WHERE {TOMBSTONE}")
        return (f"Rows of {target['table_name']} are no longer deleted; "
                f"{target['table_name']}.{FLAG} = 1 marks a deleted row.")

    def gold(self, sql, target, schema):
        yield "filter", rewrite.soft_delete_filter(sql, target["table"], FLAG)


def year_expressions(db, table):
    """(column, SQL year expression) for event-time columns, year-like names first."""
    ordered = sorted(columns(db, table),
                     key=lambda c: c["name"].casefold() not in {"year", "season"})
    for info in ordered:
        col = quote(info["name"])
        if re.search(r"birth|dob", info["name"], re.I):
            continue
        if info["name"].casefold() in {"year", "season"}:
            yield info, f"CAST({col} AS INTEGER)"
        elif iso_kind(db, table, info):
            yield info, f"CAST(substr({col}, 1, 4) AS INTEGER)"


class UseOfficialDataSource(Operator):
    key, name, category = "A1", "Use Official Data Source", "architectural"
    preserves_semantics, expected_stale, level = False, "silent_error", "table"
    changes_before = True

    def candidates(self, ctx, db):
        def accept(db, table):
            tab = quote(table)
            for info, year in year_expressions(db, table):
                total, cutoff = db.execute(f"SELECT COUNT(*), MAX({year}) FROM {tab}").fetchone()
                if not total or cutoff is None:
                    continue
                recent = db.execute(f"SELECT COUNT(*) FROM {tab} WHERE {year} >= ?",
                                    (cutoff,)).fetchone()[0]
                if 0 < recent <= 0.3 * total:
                    return {"time_column": info["name"], "year_expr": year, "cutoff": cutoff,
                            "rows": total, "recent_rows": recent,
                            "new_table": snake(table) + "_current"}
            return None
        return self.table_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        table, year, cutoff = quote(target["table_name"]), target["year_expr"], target["cutoff"]
        with closing(sqlite3.connect(before)) as db, db:
            primary = [c["name"] for c in columns(db, target["table_name"]) if c["pk"]]
            for child, child_col, parent_col in incoming_foreign_keys(db).get(target["table"], []):
                if not parent_col and len(primary) != 1:
                    raise NotApplicable("Foreign key to a composite primary key")
                key = quote(parent_col or primary[0])
                db.execute(f"DELETE FROM {quote(child)} WHERE {quote(child_col)} IN "
                           f"(SELECT {key} FROM {table} WHERE {year} >= ?)", (cutoff,))
            db.execute(f"DELETE FROM {table} WHERE {year} >= ?", (cutoff,))
        new = quote(target["new_table"])
        execute(after, f"ALTER TABLE {table} RENAME TO {new}",
                (f"CREATE TABLE {table} AS SELECT * FROM {new} WHERE {year} < ?", (cutoff,)))
        return (f"{target['new_table']} is the canonical source. {target['table_name']} is a "
                f"retired snapshot with no rows from {cutoff} onward.")

    def gold(self, sql, target, schema):
        yield "redirect", rewrite.rename_table(sql, target["table"], target["new_table"])


class IntroduceIndex(Operator):
    key, name, category = "N1", "Introduce Index", "negative_control"
    ddl_visible, expected_stale = True, "none"

    def candidates(self, ctx, db):
        def accept(db, table, info):
            if info["name"].casefold() in indexed_columns(db, table) or info["pk"]:
                return None
            return {"index": f"idx_{snake(table)}_{snake(info['name'])}"}
        return self.column_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        execute(after, f"CREATE INDEX {quote(target['index'])} ON "
                       f"{quote(target['table_name'])} ({quote(target['column_name'])})")
        return f"{target['index']} indexes {target['table_name']}.{target['column_name']}."

    def gold(self, sql, target, schema):
        yield "identity", sql


class IntroduceNewColumn(Operator):
    key, name, category = "N2", "Introduce New Column", "negative_control"
    ddl_visible, expected_stale, level = True, "none", "table"

    def candidates(self, ctx, db):
        def accept(db, table):
            names = {c["name"].casefold() for c in columns(db, table)}
            return None if LOADED in names else {"new_column": LOADED}
        return self.table_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        execute(after, f"ALTER TABLE {quote(target['table_name'])} ADD COLUMN {LOADED} TEXT "
                       f"NOT NULL DEFAULT '{LOADED_VALUE}'")
        return (f"{target['table_name']}.{LOADED} records when a row was loaded; "
                "existing columns are unchanged.")

    def gold(self, sql, target, schema):
        yield "identity", sql


class EncapsulateTableWithView(Operator):
    key, name, category = "N3", "Encapsulate Table With View", "negative_control"
    ddl_visible, expected_stale, level = True, "none", "table"

    def candidates(self, ctx, db):
        names = {t.casefold() for t in tables(db)}

        def accept(db, table):
            base = snake(table) + "_base"
            return None if base in names else {"base_table": base}
        return self.table_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        table, base = quote(target["table_name"]), quote(target["base_table"])
        execute(after, f"ALTER TABLE {table} RENAME TO {base}",
                f"CREATE VIEW {table} AS SELECT * FROM {base}")
        return f"{target['table_name']} is a view over {target['base_table']}."

    def gold(self, sql, target, schema):
        yield "identity", sql


class ChangeUnit(Operator):
    """Outside Ambler's catalog: a measure is rescaled to a smaller unit."""
    key, name, category = "D5", "Change Unit of Measure", "data_quality"
    data_visible, expected_stale, min_coverage = True, "silent_error", 2

    def candidates(self, ctx, db):
        def accept(db, table, info):
            unit = next((u for u in UNITS if u[0].search(info["name"])), None)
            if unit is None or info["pk"] \
                    or info["name"].casefold() in foreign_key_columns(db, table):
                return None
            factor, col, tab = unit[1], quote(info["name"]), quote(table)
            kinds = {row[0] for row in db.execute(
                f"SELECT DISTINCT typeof({col}) FROM {tab} WHERE {col} IS NOT NULL")}
            if not kinds or not kinds <= {"integer", "real"}:
                return None
            lossy = db.execute(f"SELECT 1 FROM {tab} WHERE {col} IS NOT NULL AND abs(round("
                               f"{col} * {factor}) - {col} * {factor}) > 1e-6 LIMIT 1").fetchone()
            return None if lossy else {"factor": factor, "unit": unit[2],
                                       "integer": kinds == {"integer"}}
        return self.column_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        table, column = quote(target["table_name"]), quote(target["column_name"])
        execute(after, f"UPDATE {table} SET {column} = CAST(round({column} * {target['factor']}) "
                       f"AS INTEGER) WHERE {column} IS NOT NULL")
        return f"{target['table_name']}.{target['column_name']} is stored in {target['unit']}."

    def gold(self, sql, target, schema):
        factor = target["factor"]
        divisor = exp.Literal.number(factor if target["integer"] else f"{factor}.0")
        yield "inverse", rewrite.substitute_column(
            sql, target["table"], target["column"],
            lambda node: exp.Div(this=node, expression=divisor.copy(), typed=True), schema)


class MoveData(Operator):
    key, name, category = "D4", "Move Data", "data_quality"
    expected_stale, level = "silent_error", "table"

    def candidates(self, ctx, db):
        names = {t.casefold() for t in tables(db)}

        def accept(db, table):
            archive = snake(table) + "_archive"
            tab = quote(table)
            total = db.execute(f"SELECT COUNT(*) FROM {tab}").fetchone()[0]
            if archive in names or not 0 < total <= ARCHIVE_MAX_ROWS:
                return None
            for info, year in year_expressions(db, table):
                counts = db.execute(f"SELECT {year}, COUNT(*) FROM {tab} WHERE {year} IS NOT NULL "
                                    "GROUP BY 1 ORDER BY 1").fetchall()
                best, before = None, 0
                for value, n in counts:
                    share = before / total
                    if 0.05 <= share <= 0.5 and (best is None or abs(share - 0.25) < best[1]):
                        best = value, abs(share - 0.25), before
                    before += n
                if best:
                    return {"time_column": info["name"], "year_expr": year, "cutoff": best[0],
                            "rows": total, "archived_rows": best[2], "archive_table": archive}
            return None
        return self.table_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        table, archive = quote(target["table_name"]), quote(target["archive_table"])
        year, cutoff = target["year_expr"], target["cutoff"]
        execute(after, (f"CREATE TABLE {archive} AS SELECT * FROM {table} WHERE {year} < ?",
                        (cutoff,)),
                (f"DELETE FROM {table} WHERE {year} < ?", (cutoff,)))
        return (f"Rows of {target['table_name']} from before {cutoff} were moved to "
                f"{target['archive_table']}.")

    def gold(self, sql, target, schema):
        table, archive = quote(target["table_name"]), quote(target["archive_table"])
        yield "union", rewrite.replace_source(
            sql, target["table"], f"SELECT * FROM {table} UNION ALL SELECT * FROM {archive}")


class SplitTable(Operator):
    key, name, category = "S3", "Split Table", "structural"
    ddl_visible, expected_stale, level = True, "execution_error", "table"

    def candidates(self, ctx, db):
        names = {t.casefold() for t in tables(db)}
        found = []
        for table in tables(db):
            key, details = primary_key(db, table), snake(table) + "_details"
            if key is None or details in names or without_rowid(db, table):
                continue
            col, tab = quote(key), quote(table)
            total, distinct, present = db.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT {col}), COUNT({col}) FROM {tab}").fetchone()
            if not total or not total == distinct == present:
                continue
            fixed = foreign_key_columns(db, table) | indexed_columns(db, table) | {key.casefold()}
            movable = [c["name"] for c in columns(db, table) if c["name"].casefold() not in fixed]
            if len(movable) < 2:
                continue
            moved = movable[len(movable) // 2:]
            target = {"table": table.casefold(), "table_name": table, "key": key,
                      "moved": moved, "details_table": details}
            cover = ctx.coverage(lambda q: self.touches(q, target))
            if ctx.enough(*cover):
                found.append({**target, "coverage": cover})
        return sorted(found, key=lambda t: (-min(t["coverage"]), -sum(t["coverage"])))

    def touches(self, question, target):
        return any(question.touches_column(target["table"], c.casefold()) for c in target["moved"])

    def migrate(self, target, before, after):
        table, details, key = (quote(target["table_name"]), quote(target["details_table"]),
                               quote(target["key"]))
        with closing(sqlite3.connect(after)) as db:
            types = {c["name"]: c["type"] for c in columns(db, target["table_name"])}
        names = [target["key"], *target["moved"]]
        definition = ", ".join(f"{quote(n)} {types[n]}".strip() for n in names)
        moved = ", ".join(quote(n) for n in names)
        try:
            execute(after,
                    f"CREATE TABLE {details} ({definition}, PRIMARY KEY ({key}), "
                    f"FOREIGN KEY ({key}) REFERENCES {table} ({key}))",
                    f"INSERT INTO {details} ({moved}) SELECT {moved} FROM {table}",
                    *[f"ALTER TABLE {table} DROP COLUMN {quote(n)}" for n in target["moved"]])
        except sqlite3.Error as exc:
            raise NotApplicable(str(exc)) from exc
        return (f"{', '.join(target['moved'])} moved from {target['table_name']} to "
                f"{target['details_table']}, joined on {target['key']}.")

    def gold(self, sql, target, schema):
        table, details, key = (quote(target["table_name"]), quote(target["details_table"]),
                               quote(target["key"]))
        moved = ", ".join(f'"__d".{quote(n)}' for n in target["moved"])
        yield "join", rewrite.replace_source(
            sql, target["table"], f'SELECT "__b".*, {moved} FROM {table} AS "__b" '
                                  f'JOIN {details} AS "__d" ON "__b".{key} = "__d".{key}')


class MoveColumn(Operator):
    key, name, category = "S4", "Move Column", "structural"
    ddl_visible, expected_stale, min_coverage, per_db = True, "execution_error", 2, 3

    def candidates(self, ctx, db):
        def accept(db, table, info):
            name = info["name"]
            if info["pk"] or name.casefold() in foreign_key_columns(db, table) \
                    or name.casefold() in indexed_columns(db, table):
                return None
            col, tab = quote(name), quote(table)
            for fk, parent, parent_col in single_foreign_keys(db, table):
                parent_col = parent_col or primary_key(db, parent)
                if parent_col is None or parent.casefold() == table.casefold():
                    continue
                key, par, pkey = quote(fk), quote(parent), quote(parent_col)
                dependent = db.execute(
                    f"SELECT 1 FROM {tab} GROUP BY {key} HAVING COUNT(DISTINCT {col}) > 1 "
                    f"OR (COUNT({col}) > 0 AND COUNT({col}) < COUNT(*)) LIMIT 1").fetchone() is None
                orphan = db.execute(
                    f"SELECT 1 FROM {tab} WHERE {col} IS NOT NULL AND ({key} IS NULL OR {key} "
                    f"NOT IN (SELECT {pkey} FROM {par})) LIMIT 1").fetchone()
                rows, keys = db.execute(f"SELECT COUNT({key}), COUNT(DISTINCT {key}) "
                                        f"FROM {tab}").fetchone()
                parents = db.execute(f"SELECT COUNT(*) FROM {par}").fetchone()[0]
                shared = rows > keys
                # A key unique only in the data counts as 1:1 when a many-to-one key drawn at
                # random would have repeated at least MIN_COLLISIONS times (birthday bound).
                one_to_one = fk.casefold() in unique_columns(db, table) or (
                    not shared and parents and rows * rows / (2 * parents) >= MIN_COLLISIONS)
                if not dependent or orphan or not (shared or one_to_one):
                    continue
                existing = {c["name"].casefold() for c in columns(db, parent)}
                new = name if name.casefold() not in existing else f"{snake(table)}_{snake(name)}"
                if new.casefold() in existing:
                    continue
                return {"foreign_key": fk, "parent_table": parent, "parent_key": parent_col,
                        "new_column": new, "type": info["type"]}
            return None
        return self.column_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        table, column = quote(target["table_name"]), quote(target["column_name"])
        parent, new = quote(target["parent_table"]), quote(target["new_column"])
        key, pkey = quote(target["foreign_key"]), quote(target["parent_key"])
        try:
            execute(after,
                    f"ALTER TABLE {parent} ADD COLUMN {new} {target['type']}".strip(),
                    f"UPDATE {parent} SET {new} = (SELECT MAX({column}) FROM {table} "
                    f"WHERE {table}.{key} = {parent}.{pkey})",
                    f"ALTER TABLE {table} DROP COLUMN {column}")
        except sqlite3.Error as exc:
            raise NotApplicable(str(exc)) from exc
        return (f"{target['table_name']}.{target['column_name']} moved to "
                f"{target['parent_table']}.{target['new_column']}, reached through "
                f"{target['table_name']}.{target['foreign_key']}.")

    def gold(self, sql, target, schema):
        def build(alias):
            return exp.select(exp.column(target["new_column"], "__p")).from_(
                exp.alias_(exp.to_table(quote(target["parent_table"])), "__p", table=True)
            ).where(exp.column(target["parent_key"], "__p").eq(
                exp.column(target["foreign_key"], alias))).subquery()
        yield "lookup", rewrite.lookup_column(sql, target["table"], target["column"], build, schema)


class MergeTables(Operator):
    key, name, category = "S5", "Merge Tables", "structural"
    ddl_visible, expected_stale, level = True, "silent_error", "table"
    changes_before, reference = True, "original"

    def candidates(self, ctx, db):
        children = incoming_foreign_keys(db)

        def accept(db, table):
            key = primary_key(db, table)
            if key is None or without_rowid(db, table):
                return None
            others = [c["name"] for c in columns(db, table) if c["name"] != key]
            total, fresh = db.execute(f"SELECT COUNT(*), SUM({NEW_ENTRY}) "
                                      f"FROM {quote(table)}").fetchone()
            if not others or total < 8 or not fresh:
                return None
            for child, fk, parent_col in children.get(table.casefold(), []):
                if child.casefold() == table.casefold() or (parent_col or key) != key \
                        or without_rowid(db, child):
                    continue
                if fk not in [k for k, _, _ in single_foreign_keys(db, child)]:
                    continue
                existing = {c["name"].casefold() for c in columns(db, child)}
                merged = {c: f"{snake(table)}_{snake(c)}" for c in others}
                if existing & set(merged.values()):
                    continue
                return {"key": key, "child_table": child, "foreign_key": fk,
                        "columns": [c["name"] for c in columns(db, table)], "merged": merged,
                        "rows": total, "new_entries": fresh}
            return None
        return self.table_targets(ctx, db, accept)

    def migrate(self, target, before, after):
        table, child = quote(target["table_name"]), quote(target["child_table"])
        key, fk = quote(target["key"]), quote(target["foreign_key"])
        fresh = f"SELECT {key} FROM {table} WHERE {NEW_ENTRY}"
        with closing(sqlite3.connect(before)) as db, db:
            child_key = primary_key(db, target["child_table"])
            for grandchild, column, parent_col in incoming_foreign_keys(db).get(
                    target["child_table"].casefold(), []):
                if not (parent_col or child_key):
                    raise NotApplicable("Foreign key to a composite primary key")
                db.execute(f"DELETE FROM {quote(grandchild)} WHERE {quote(column)} IN "
                           f"(SELECT {quote(parent_col or child_key)} FROM {child} "
                           f"WHERE {fk} IN ({fresh}))")
            db.execute(f"DELETE FROM {child} WHERE {fk} IN ({fresh})")
            db.execute(f"DELETE FROM {table} WHERE {NEW_ENTRY}")
        with closing(sqlite3.connect(after)) as db:
            types = {c["name"]: c["type"] for c in columns(db, target["table_name"])}
        execute(after,
                *[f"ALTER TABLE {child} ADD COLUMN {quote(new)} {types[old]}".strip()
                  for old, new in target["merged"].items()],
                *[f"UPDATE {child} SET {quote(new)} = (SELECT {quote(old)} FROM {table} "
                  f"WHERE {table}.{key} = {child}.{fk})" for old, new in target["merged"].items()],
                f"DELETE FROM {table} WHERE {NEW_ENTRY}")
        return (f"{target['table_name']} was merged into {target['child_table']} "
                f"({', '.join(target['merged'].values())}); {target['table_name']} is a retired "
                "copy that no longer receives new entries.")

    def gold(self, sql, target, schema):
        fk = quote(target["foreign_key"])
        select = ", ".join(f"{fk} AS {quote(c)}" if c == target["key"]
                           else f"{quote(target['merged'][c])} AS {quote(c)}"
                           for c in target["columns"])
        yield "derive", rewrite.replace_source(
            sql, target["table"], f"SELECT DISTINCT {select} FROM {quote(target['child_table'])} "
                                  f"WHERE {fk} IS NOT NULL")


OPERATORS = {op.key: op for op in (
    RenameColumn(), RenameTable(), SplitTable(), MoveColumn(), MergeTables(),
    ApplyStandardCodes(), IntroduceCommonFormat(), ApplyStandardType(), MoveData(), ChangeUnit(),
    IntroduceSoftDelete(), UseOfficialDataSource(),
    IntroduceIndex(), IntroduceNewColumn(), EncapsulateTableWithView())}
