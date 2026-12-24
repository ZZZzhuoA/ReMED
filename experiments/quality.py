"""Reference checks for the revised single-step transfer cohort only."""
from contextlib import closing
import hashlib

from migrations.operators import OPERATORS, UseOfficialDataSource
from migrations.db import connect, quote
from sql_utils import equivalent, TOKEN


def strict_group(sql, names):
    import sqlglot
    from sqlglot import exp
    known = set(names)
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
        known.update(x.alias.casefold() for x in tree.find_all(exp.Alias))
        known.update(x.name.casefold() for x in tree.find_all(exp.TableAlias))
    except sqlglot.errors.SqlglotError:
        pass
    result = []
    for match in TOKEN.finditer(sql):
        token = match.group()
        if token.startswith(('--', '/*')) or token == ';':
            continue
        quoted_value = token.startswith('"') and token[1:-1].replace('""', '"').casefold() not in known
        literal = token.startswith("'") or token[0].isdigit() or quoted_value
        result.append('?' if literal else token.strip('"`[]').casefold())
    return hashlib.sha256(' '.join(result).encode()).hexdigest()


class NullSafeOfficialSource(UseOfficialDataSource):
    def migrate(self, target, before, after):
        note = super().migrate(target, before, after)
        # The retired source must retain undated records as well as old dated rows.
        with closing(connect(after, readonly=False)) as db, db:
            db.execute(f"INSERT INTO {quote(target['table_name'])} SELECT * FROM {quote(target['new_table'])} "
                       f"WHERE {target['year_expr']} IS NULL")
        with closing(connect(before)) as old, closing(connect(after)) as current:
            a = old.execute('SELECT * FROM ' + quote(target['table_name'])).fetchall()
            b = current.execute('SELECT * FROM ' + quote(target['table_name'])).fetchall()
            if not equivalent(a, b, 'SELECT * FROM source'):
                raise ValueError('A1 retired snapshot does not preserve the entire historical table')
        return note


def operator(key):
    return NullSafeOfficialSource() if key == 'A1' else OPERATORS[key]


def schema_names(db):
    from migrations.db import tables, columns
    return {t.casefold() for t in tables(db)} | {c['name'].casefold() for t in tables(db) for c in columns(db, t)}


def verify_merge_overlap(source, after, target):
    """Validate common keys, without claiming every parent has a child projection."""
    with closing(connect(after)) as db:
        db.execute('ATTACH DATABASE ? AS _single_reference', (source.resolve().as_uri() + '?mode=ro',))
        tests = [f"NOT (p.{quote(old)} IS c.{quote(new)})" for old, new in target['merged'].items()]
        sql = (f"SELECT 1 FROM _single_reference.{quote(target['table_name'])} AS p "
               f"JOIN main.{quote(target['child_table'])} AS c ON p.{quote(target['key'])}=c.{quote(target['foreign_key'])} "
               'WHERE ' + ' OR '.join(tests) + ' LIMIT 1')
        if db.execute(sql).fetchone():
            raise ValueError('S5 values disagree on overlapping parent keys')
