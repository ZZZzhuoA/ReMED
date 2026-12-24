"""Bounded SQLite observations. Open database snapshots read-only."""
import sqlite3
from contextlib import closing
from pathlib import Path


def connect(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, cached_statements=0)


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def capture(path):
    out={}
    with closing(connect(path)) as d:
        d.text_factory=lambda s:s.decode('utf8','replace')
        for t,kind,sql in d.execute("SELECT name,type,sql FROM sqlite_schema WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name"):
            name=quote(t)
            try:
                cols=list(d.execute('pragma table_info('+name+')'))
                keys=list(d.execute('pragma foreign_key_list('+name+')'))
                rows=d.execute('SELECT * FROM '+name+' LIMIT 192').fetchall()
            except Exception as ex:
                print('skip invalid source',t,ex);continue
            def norm(x):return None if isinstance(x,bytes) or len(str(x))>300 else x
            out[t.lower()]=dict(kind=kind,columns=[c[1].lower() for c in cols],types=[c[2] for c in cols],
                pk=[r[1].lower() for r in sorted(cols,key=lambda r:r[5]) if r[5]],
                fk=[[str(y or '').lower() for y in r[2:5]] for r in keys],
                defaults={r[1].lower():r[4] for r in cols if r[4]!=None},
                rows=[[norm(x) for x in row] for row in rows])
    return out
