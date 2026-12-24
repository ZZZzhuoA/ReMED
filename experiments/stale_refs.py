"""Detect generated SQL that relies on the pre-change form of an event's target.

Each rule mirrors one operator in migrations/operators.py. A rule returns True when
the SQL uses the old form, False when it does not, and None when the SQL does not
parse. Rules are conservative: displaying a changed column without filtering on
it, or being wrong in a new way, does not count as stale.
"""

import re

import sqlglot
from sqlglot import exp

FLAG = "is_deleted"
ISO_DATE = re.compile(r"\d{4}-\d{2}")
ISO_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2} \d")
DATE_FUNCTIONS = {"strftime", "date", "datetime", "julianday", "time"}
COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.In, exp.Between)


def function_name(node):
    """SQLite spelling; sqlglot maps STRFTIME and friends onto generic nodes."""
    return node.sql(dialect="sqlite").split("(", 1)[0].strip().casefold()


def string_literals(nodes):
    return [n.this for n in nodes if isinstance(n, exp.Literal) and n.is_string]


def stale_reference(spec, sql):
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None
    if tree is None:
        return None
    target = spec["target"]
    table = target["table_name"].casefold()
    aliases = {t.alias_or_name.casefold(): t.name.casefold() for t in tree.find_all(exp.Table)}
    tables = set(aliases.values())
    op = spec["operator"]

    if op in ("N1", "N2", "N3"):
        return False
    if op in ("S2", "A1", "S5"):
        return table in tables
    if op == "R1":
        return table in tables and not any(c.name.casefold() == FLAG
                                           for c in tree.find_all(exp.Column))
    if op == "D4":
        return table in tables and target["archive_table"].casefold() not in tables

    def bound(node, names):
        if not isinstance(node, exp.Column) or node.name.casefold() not in names:
            return False
        qualifier = node.table.casefold()
        return aliases.get(qualifier) == table if qualifier else table in tables

    if op == "S3":
        moved = {c.casefold() for c in target["moved"]}
        return target["details_table"].casefold() not in tables and any(
            bound(c, moved) for c in tree.find_all(exp.Column))

    column = target["column_name"].casefold()

    def is_target(node):
        return bound(node, {column})

    targets = [c for c in tree.find_all(exp.Column) if is_target(c)]
    if op in ("S1", "S4"):
        return bool(targets)
    if op == "D5":
        for node in targets:
            child, parent = node, node.parent
            while isinstance(parent, (exp.Paren, exp.Cast)):
                child, parent = parent, parent.parent
            if isinstance(parent, (exp.Count, exp.Ordered, exp.Group)):
                continue
            rescaled = (isinstance(parent, exp.Div) and parent.this is child
                        and isinstance(parent.expression, exp.Literal)
                        and not parent.expression.is_string)
            if not rescaled:
                return True
        return False

    def compared_raw(literal_ok):
        """A comparison with the bare target column on one side and an old-form literal."""
        for node in tree.find_all(*COMPARISONS):
            if isinstance(node, exp.In):
                sides, others = [node.this], node.expressions
            elif isinstance(node, exp.Between):
                sides, others = [node.this], [node.args.get("low"), node.args.get("high")]
            else:
                sides, others = [node.this, node.expression], [node.this, node.expression]
            if any(is_target(s) for s in sides) and any(
                    literal_ok(v) for v in string_literals(o for o in others if o is not None)):
                return True
        return False

    if op == "D1":
        labels = {label.casefold() for label in target["codes"]}
        return compared_raw(lambda v: v.casefold() in labels)

    def enclosing(node):
        parent = node.parent
        while isinstance(parent, (exp.TsOrDsToTimestamp, exp.TsOrDsToDate, exp.Paren)):
            parent = parent.parent
        return parent

    parents = [p for p in map(enclosing, targets) if isinstance(p, exp.Func)]
    if op == "D2":
        if target["kind"] == "datetime":
            return compared_raw(ISO_DATETIME.search)
        for func in parents:
            if function_name(func) in DATE_FUNCTIONS:
                return True
            start = func.args.get("start") if isinstance(func, exp.Substring) else None
            if start is not None and start.is_int and int(start.this) in (6, 9):
                return True
        return compared_raw(ISO_DATE.search)
    if op == "D3":
        for func in parents:
            name = function_name(func)
            modifiers = [v.casefold() for v in string_literals(func.iter_expressions())]
            if name in DATE_FUNCTIONS and "unixepoch" not in modifiers:
                return True
            if isinstance(func, exp.Substring):
                return True
        return compared_raw(lambda v: bool(ISO_DATE.search(v))) or any(
            isinstance(c.parent, exp.Like) for c in targets)
    return False
