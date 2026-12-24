from .catalog import *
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
    def __init__(self,version,bank,current,ddl):
        self.version=version;self.bank=bank;self.db=check_db(ddl)
        self.cat=Catalog(bank['schema'],current,self.db)
        self.evidence=defaultdict(dict);self.local={};self.context={}
        self.nodes=defaultdict(list);self.changes=Counter()
        for i,entry in bank['entries'].items():
            for j,s in enumerate(entry['slots']):
                t=s['table']
                if not self.cat.names.get(t):continue
                self.nodes[(t,'*')].append([i,j,'scope'])
                for f,roles in s['fields'].items():
                    path=self.cat.field(t,f)
                    if not path:continue
                    key=(t,f,path)
                    rule,pairs,count=self.cat.infer(s,f)
                    self.nodes[key].append([i,j,roles])
                    self.local[i,j,f]=(key,rule,pairs)
                    # A duplicate query or self-join never supplies an extra vote.
                    self.context[i,j]=tuple(sorted(s['guards'].items())) if s['scoped'] else ()
                    if pairs:self.evidence[key][entry['identity']]=(i,rule,pairs,self.context[i,j])
    def decide(self,i,j,f,share):
        key,r,pairs=self.local[i,j,f]
        if r:return r,[],('identity' if r==ID else 'local')
        if not share:return ID,[],'unconfirmed'
        own=self.bank['entries'][i]['identity']
        donors={h:v for h,v in self.evidence[key].items() if h!=own}
        opinions={v[1] for v in donors.values() if v[1]}
        reason='shared'
        if len(opinions)>1:
            # Split on a sufficient predicate context. Reject disagreeing or unobserved leaves.
            ctx=self.context.get((i,j),())
            if not ctx:return ID,[],'ambiguous'
            donors={h:v for h,v in donors.items() if v[3]==ctx}
            opinions={v[1] for v in donors.values() if v[1]}
            if len(opinions)!=1:return ID,[],'ambiguous'
            reason='context_split'
        if not opinions or ID in opinions:return ID,[],'no_change'
        rule=next(iter(opinions))
        if not self.cat.valid(rule,pairs):return ID,[],'local_veto'
        if any(not self.cat.valid(rule,v[2]) for v in donors.values()):return ID,[],'donor_veto'
        ids=sorted({h for h,v,_,_ in donors.values() if v==rule})
        if len(ids)<2:return ID,[],'low_support'
        return rule,ids,reason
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
            log.append(dict(slot=j,field=f,path=path,rule=r,donors=ids,reason=reason,n=len(self.local[i,j,f][2])))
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
    def export(self):
        return dict(version=self.version,dependencies=[[list(k),v] for k,v in self.nodes.items()],sources=self.cat.names)
    def close(self):self.db.close()
