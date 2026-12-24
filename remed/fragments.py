"""Version-local logical memory. No imports from benchmark or prior repair engines."""
import re,math,sqlite3,hashlib,random,datetime,json
from collections import defaultdict,Counter
from functools import lru_cache
import sqlglot as sg
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
def q(x):return '"'+x.replace('"','""')+'"'
def norm(x):return re.sub('[^a-z0-9]','',x.lower())
def token(x):return hashlib.sha256(str(x).encode()).hexdigest()[:20]
def cols(d):return d['columns']
def rows(d):return [dict(zip(cols(d),r)) for r in d['rows']]
def schema(obs):return {t:{k:v for k,v in d.items() if k!='rows'} for t,d in obs.items()}
def tag(c):
    kinds={exp.Where:'filter',exp.Having:'having',exp.Order:'order',exp.Group:'grain',exp.Join:'join',exp.Select:'output'}
    x=c
    if x is not None:
        while x:
            if isinstance(x,exp.AggFunc):return 'aggregate'
            if type(x) in kinds:return kinds[type(x)]
            x=x.parent
    return 'expression'
def split(sql,old):
    tree=sg.parse_one(sql,read='sqlite')
    if not isinstance(tree,exp.Query):raise ValueError('not a query')
    scopes=list(traverse_scope(tree));slots=[];byalias={};frags=[]
    for idx,s in enumerate(scopes):
        m=byalias[id(s)]={}
        for alias,(_,t) in s.selected_sources.items():
            a=alias.lower();m[a]=None
            if not isinstance(t,exp.Table):continue
            tab=t.name.lower()
            if t.db or tab not in old:raise ValueError('unknown physical source')
            p=t.this.meta
            slot=dict(scope=idx,table=tab,alias=a,explicit=bool(t.alias),lo=p['start'],hi=p['end']+1,guards={},fields=defaultdict(set))
            m[a]=slot;slots.append(slot)
        if not isinstance(s.expression,exp.Select):continue
        for part in ('expressions','joins','where','group','having','order','limit','distinct'):
            v=s.expression.args.get(part)
            for x in v if isinstance(v,list) else ([v] if v else []):
                frags.append(dict(scope=idx,kind=part,expression=x.sql(dialect='sqlite')))
    for s in scopes:
        m=byalias[id(s)]
        w=s.expression.args.get('where')
        terms=list(w.this.flatten()) if w and isinstance(w.this,exp.And) else [w.this] if w else []
        for cond in terms:
            if not (isinstance(cond,exp.EQ) and isinstance(cond.this,exp.Column) and isinstance(cond.expression,exp.Literal)):continue
            col=cond.this;a=col.table.lower()
            v=m.get(a) if a else next(iter(m.values())) if len(m)==1 else None
            if v and col.name.lower() in cols(old[v['table']]):
                v['guards'][col.name.lower()]=cond.expression.this
        for c in s.columns:
            f=c.name.lower();a=c.table.lower();cur=s
            while cur:
                src=byalias[id(cur)]
                if a and a in src:
                    slot=src[a]
                    if slot is not None:
                        if f not in cols(old[slot['table']]):raise ValueError('unknown field')
                        slot['fields'][f].add('count' if isinstance(c.parent,exp.Count) else tag(c))
                    break
                if not a:
                    matches=[v for v in src.values() if v and f in cols(old[v['table']])]
                    if matches:
                        for v in matches:v['fields'][f].add('count' if isinstance(c.parent,exp.Count) else tag(c))
                        break
                cur=cur.parent
        if isinstance(s.expression,exp.Select):
            for x in s.expression.expressions:
                if x.is_star:
                    for a,v in m.items():
                        if v and (not isinstance(x,exp.Column) or not x.table or a==x.table.lower()):
                            for f in cols(old[v['table']]):v['fields'][f].add('star')
    slots.sort(key=lambda v:v['lo']);last=0;pieces=[]
    for v in slots:
        if v['lo']<last:raise ValueError('overlapping bindings')
        pieces.append(sql[last:v['lo']]);last=v['hi']
        v['fields']={f:sorted(r) for f,r in v['fields'].items()}
        v['raw']=sql[v['lo']:last]
    pieces.append(sql[last:])
    if not slots:raise ValueError('no sources')
    return dict(parts=pieces,slots=slots,fragments=frags)
def write_history(hist,sqls):
    bank=dict(schema=schema(hist),entries={},unsupported={})
    for i,sql in sqls.items():
        try:entry=split(sql,hist)
        except Exception as e:
            bank['unsupported'][i]=str(e)[:140];continue
        entry['identity']=token(sql)
        for s in entry['slots']:
            t=s['table'];d=hist[t]
            key=d['pk'] or cols(d)[:3]
            fields=list(dict.fromkeys(key+list(s['fields'])))
            rng=random.Random(token((entry['identity'],t)))
            support=[j for j,row in enumerate(d['rows']) if all(str(row[cols(d).index(k)])==v for k,v in s['guards'].items())]
            # Prefer concrete witnesses for the actual condition. If absent, keep general samples only.
            s['scoped']=bool(support and s['guards'])
            support=support or list(range(len(d['rows'])))
            selected=rng.sample(support,min(16,len(support)))
            s['anchors']=key
            s['witnesses']=[{f:d['rows'][j][cols(d).index(f)] for f in fields} for j in selected]
        bank['entries'][i]=entry
    return bank
