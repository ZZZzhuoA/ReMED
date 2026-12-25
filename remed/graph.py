import re
import sqlite3
from collections import defaultdict

from .catalog import Catalog, unique
from .fragments import cols, q, token


def check_db(ddl):
    db=sqlite3.connect(':memory:')
    db.execute('pragma trusted_schema=OFF')
    for s in re.split(r'(?im)^(?=CREATE (?:TABLE|VIEW) )',ddl)[1:]:
        if 'sqlite_sequence' in s.split('(')[0].lower():continue
        db.execute(s.strip())
    db.execute('pragma query_only=ON')
    return db
ID=('id',None)
class Graph:
    """Index local decisions once. Borrowed rules never become evidence."""

    def __init__(self, bank, current, ddl):
        self.bank = bank
        self.db = check_db(ddl)
        self.cat = Catalog(bank['schema'], current)
        self.local = {}
        self.evidence = defaultdict(dict)
        self.nodes = set()
        for i, entry in bank['entries'].items():
            for j, slot in enumerate(entry['slots']):
                table = slot['table']
                if not self.cat.names.get(table):
                    continue
                for field in slot['fields']:
                    path = self.cat.field(table, field)
                    if not path:
                        continue
                    key = (table, field, path)
                    rule, pairs = self.cat.infer(slot, field)
                    self.nodes.add(key)
                    self.local[i, j, field] = (key, rule, len(pairs))
                    # Repeated SQL and self-joins occupy one position per dependency.
                    if pairs:
                        self.evidence[key][entry['identity']] = (i, rule)

    def decide(self, i, j, f, share):
        """Prefer a local rule, then require unanimity among other confirmed SQLs."""
        key, local, _ = self.local[i, j, f]
        if local is not None:
            return local, [], 'local'
        if not share:
            return ID, [], 'off'
        own = self.bank['entries'][i]['identity']
        votes = {h: rule for h, (_, rule) in self.evidence[key].items()
                 if h != own and rule is not None}
        rules = set(votes.values())
        if len(rules) > 1:
            return ID, [], 'disagree'
        if len(votes) < 2:
            return ID, [], 'low_support'
        rule = next(iter(rules))
        if rule == ID:
            return ID, [], 'identity'
        return rule, sorted(votes), 'agreed'

    def source(self,i,j,s,share,log):
        t=s['table'];cat=self.cat;u,flag,archive=cat.access(t)
        fields=s['fields'];joins={};select=[];changed=bool(flag or archive)
        tab=q(u)
        if archive:
            names=', '.join(map(q,cols(cat.cur[u])))
            tab='(SELECT '+names+' FROM '+tab+' UNION ALL SELECT '+names+' FROM '+q(archive)+')'
        log.append(dict(slot=j,old=t,source=u,scope=flag,archive=archive))
        for f in cols(cat.old[t]):
            if f not in fields:continue
            path=cat.field(t,f)
            if not path:raise ValueError('unmapped field '+t+'.'+f)
            v,y,k,p=path;alias='b'
            if k:
                assert unique(cat.cur[v],p)
                a=(v,k,p)
                if a not in joins:joins[a]='j'+str(len(joins))
                alias=joins[a]
            r,ids,reason=self.decide(i,j,f,share)
            if fields[f]==['count'] and r!=ID:
                # A non-distinct COUNT reads only nullness for total, null-preserving conversions.
                if r[0] in ('ratio','space','iso8'):r,ids,reason=ID,[],'null_invariant'
            expr=cat.sql(r,alias+'.'+q(y))
            select.append(expr+' AS '+q(f))
            changed|=bool(k or f!=y or r!=ID)
            log.append(dict(slot=j,field=f,path=path,rule=r,donors=ids,reason=reason,n=self.local[i,j,f][2]))
        if not changed and u==t:return s['raw']
        suffix='' if s['explicit'] else ' AS '+s['raw']
        if not changed:return tab+suffix
        stmt='SELECT '+(', '.join(select) if select else '1 AS "__present"')+' FROM '+tab+' AS b'
        for (v,k,p),a in joins.items():stmt+=' LEFT JOIN '+q(v)+' AS '+a+' ON b.'+q(k)+' = '+a+'.'+q(p)
        if flag:stmt+=' WHERE b.'+q(flag)+' = 0'
        return '('+stmt+')'+suffix
    def apply(self,share=True):
        result={};audit={}
        for i,e in self.bank['entries'].items():
            parts=e['parts'];records=[]
            try:
                text=parts[0]
                for j,s in enumerate(e['slots']):
                    text+=self.source(i,j,s,share,records)+parts[j+1]
                self.db.execute('EXPLAIN '+text)
                result[i]=text
                audit[i]=dict(ok=True,trace=records,hash=token(text))
            except (sqlite3.Error,ValueError,KeyError,TypeError) as exc:
                audit[i]=dict(ok=False,reason=str(exc)[:160],trace=records)
        return result,audit
    def close(self):self.db.close()
