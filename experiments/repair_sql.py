"""Query parsing and scope resolution used by the benchmark."""

import sqlglot
from sqlglot import exp


class UnsupportedSQL(ValueError):
    """The SQL cannot be safely classified or repaired by these operators."""


def parse(sql):
    trees = [tree for tree in sqlglot.parse(sql, read="sqlite") if tree is not None]
    if len(trees) != 1 or not isinstance(trees[0], exp.Query):
        raise UnsupportedSQL("Expected one SQLite query")
    return trees[0]


def columns_by_table(db):
    return {
        table.casefold(): {row[0].casefold() for row in db.execute(
            "SELECT name FROM pragma_table_xinfo(?)", (table,))}
        for (table,) in db.execute(
            "SELECT name FROM sqlite_schema WHERE type IN ('table', 'view') "
            "UNION SELECT name FROM sqlite_temp_schema WHERE type IN ('table', 'view')")
    }


def resolve(scope, column, schema):
    """Resolve local and correlated columns to a unique base table when possible."""
    name = column.name.casefold()
    qualifier = column.table.casefold()
    while scope is not None:
        matches = []
        for alias, (_, source) in scope.selected_sources.items():
            if qualifier and alias.casefold() != qualifier:
                continue
            if isinstance(source, exp.Table):
                if qualifier or name in schema.get(source.name.casefold(), set()):
                    matches.append((alias, source))
            elif qualifier or name in {x.casefold() for x in source.expression.named_selects}:
                matches.append((alias, None))
        if matches:
            return matches[0] if len(matches) == 1 else (None, None)
        if not scope.can_be_correlated:
            break
        scope = scope.parent
    return None, None
