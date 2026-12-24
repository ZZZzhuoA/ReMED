from .fragments import *
def compatible(t,u):
    a,b=norm(t),norm(u)
    return a==b or (len(a)>1 and (b.endswith(a) or b.startswith(a)))
def pick(t,choices):
    if t in choices:return t
    hits=[c for c in choices if compatible(t,c)]
    return hits[0] if len(hits)==1 else None
def relation(t,old,cur):
    fields=cols(old[t])
    def overlap(u):return sum(bool(pick(c,cols(cur[u]))) for c in fields)/len(fields)
    matches=[u for u in cur if u not in old and compatible(t,u) and overlap(u)>=.5]
    if t in cur:
        direct=[u for u in matches if re.search('current|latest|live',u) and overlap(u)>=overlap(t) and not cur[t]['pk']]
        if len(direct)==1:return direct[0]
        return t
    choices=matches or [u for u in cur if u not in old and overlap(u)>=.8]
    if not choices:return None
    score=lambda u:(overlap(u),bool(cur[u]['pk']),-abs(len(fields)-len(cols(cur[u]))))
    best=max(choices,key=score)
    return best if sum(score(u)==score(best) for u in choices)==1 else None
def unique(d,c):
    return d['pk']==[c]
class Catalog:
    def __init__(self,old,cur,db):
        self.old=old;self.cur=cur;self.db=db
        self.names={t:relation(t,old,cur) for t in old}
        self.data={u:rows(d) for u,d in cur.items()}
        self.dicts={}
        self.resolved={}
        self.indexes={}
        for u,d in cur.items():
            if len(cols(d))==2 and len(d['pk'])==1 and u not in old:
                k=d['pk'][0];v=next(x for x in cols(d) if x!=k)
                self.dicts[u]=(k,v,{r[k]:r[v] for r in self.data[u]})
    def field(self,t,c):
        if (t,c) not in self.resolved:self.resolved[t,c]=self.resolve(t,c)
        return self.resolved[t,c]
    def resolve(self,t,c):
        u=self.names[t]
        if not u:return
        d=self.cur[u];o=self.old[t]
        if c in cols(d):return (u,c,None,None)
        new=[x for x in cols(d) if x not in cols(o)]
        y=pick(c,new)
        if y:return (u,y,None,None)
        paths=set()
        for v,e in self.cur.items():
            if v==u:continue
            prior={x for src,dst in self.names.items() if dst==v for x in cols(self.old[src])}
            y=pick(c,[x for x in cols(e) if x not in prior])
            if not y:continue
            for parent,k,p in d['fk']+o['fk']:
                if (parent==v or self.names.get(parent)==v) and k in cols(d):
                    p=p or (e['pk'] or [''])[0]
                    if unique(e,p):paths.add((v,y,k,p))
            for parent,k,p in e['fk']:
                if parent in (t,u) and unique(e,k) and p in cols(d):paths.add((v,y,p,k))
        if len(paths)==1:return next(iter(paths))
        if len(new)==1 and len(set(cols(o))-set(cols(d)))==1 and not d['defaults'].get(new[0]):return (u,new[0],None,None)
    def access(self,t):
        u=self.names[t];d=self.cur[u]
        flags=[k for k in set(cols(d))-set(cols(self.old[t])) if re.search('deleted|inactive|tombstone',k) and str(d['defaults'].get(k)).strip('() ')=='0' and all(r[k] in (0,1) for r in self.data[u])]
        flag=flags[0] if len(flags)==1 else None
        archives=[v for v in self.cur if v!=u and v not in self.old and 'archive' in v and compatible(t,v) and set(cols(self.cur[v]))==set(cols(d))]
        return u,flag,archives[0] if len(archives)==1 else None
    def index(self,u,keys):
        k=(u,tuple(keys))
        if k not in self.indexes:
            out={}
            for r in self.data[u]:
                a=tuple(r.get(c) for c in keys)
                if None not in a:out[a]=None if a in out else r
            self.indexes[k]=out
        return self.indexes[k]
    def aligned(self,s,c):
        t=s['table'];link=self.field(t,c)
        if not link:return []
        v,y,k,p=link;u,flag,archive=self.access(t)
        keys=[f for f in s['anchors'] if f!=c and self.field(t,f) and not self.field(t,f)[2]]
        if not self.old[t]['pk']:
            keys=[f for f in keys if f in cols(self.cur[u])]
        if not keys:return []
        phys=[self.field(t,f)[1] for f in keys]
        pairs=[]
        for w in s['witnesses']:
            anchor=tuple(w[f] for f in keys)
            if None in anchor or w[c]==None:continue
            r=self.index(u,phys).get(anchor)
            if not r and archive:r=self.index(archive,phys).get(anchor)
            if not r or (flag and r.get(flag)):continue
            if k:r=self.index(v,[p]).get((r[k],))
            if r and r[y]!=None:pairs.append((w[c],r[y]))
        return pairs
    def decode(self,rule,b):
        name,param=rule
        if name=='id':return b
        if name=='lookup':return self.dicts[param][2].get(b)
        if name=='ratio':return float(b)/param
        if name=='iso8':
            if not re.fullmatch('[0-9]{8}',str(b)):return None
            return str(b)[:4]+'-'+str(b)[4:6]+'-'+str(b)[6:]
        if name=='space':return str(b).replace('T',' ')
        if name=='epoch':return datetime.datetime.fromtimestamp(int(b),datetime.timezone.utc).strftime(param)
    def valid(self,rule,pairs):
        try:
            for a,b in pairs:
                v=self.decode(rule,b)
                if v!=a and not (isinstance(a,(int,float)) and isinstance(v,(int,float)) and math.isclose(a,v,rel_tol=1e-9,abs_tol=1e-8)):return False
            return True
        except (ValueError,TypeError,OverflowError,OSError):return False
    def infer(self,s,c):
        t=s['table'];pairs=self.aligned(s,c);link=self.field(t,c)
        if not link:return None,[],0
        if not pairs:return None,pairs,0
        support=len(set(pairs))
        if self.valid(('id',None),pairs):
            return (('id',None) if support>=2 else None),pairs,support
        proposals=[('iso8',None),('space',None),('epoch','%Y-%m-%d'),('epoch','%Y-%m-%d %H:%M:%S')]
        for a,b in pairs:
            if isinstance(a,(int,float)) and isinstance(b,(int,float)) and a:
                x=round(b/a,8)
                if x>0 and x!=1:proposals.append(('ratio',x))
                break
        for u in self.dicts:
            if u!=link[0]:proposals.append(('lookup',u))
        good=[r for r in proposals if self.valid(r,pairs)]
        if len(good)==1 and (support>=2 or (good[0][0]=='lookup' and support==1)):return good[0],pairs,support
        return None,pairs,support
    def sql(self,r,expr):
        name,x=r
        if name=='id':return expr
        if name=='ratio':return '('+expr+' / '+str(float(x))+')'
        if name=='space':return "REPLACE("+expr+", 'T', ' ')"
        if name=='iso8':return "SUBSTR("+expr+",1,4)||'-'||SUBSTR("+expr+",5,2)||'-'||SUBSTR("+expr+",7,2)"
        if name=='epoch':return "strftime('"+x+"',"+expr+",'unixepoch')"
        if name=='lookup':
            k,v,_=self.dicts[x]
            return '(SELECT z.'+q(v)+' FROM '+q(x)+' AS z WHERE z.'+q(k)+' = '+expr+')'
        raise ValueError('bad rule')
