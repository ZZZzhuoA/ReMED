"""Development controls from the registered field and display experiments."""
from collections import Counter, defaultdict

from .fragments import cols, q
from .graph import Graph, ID


class Plurality(Graph):
 """Field-only voting control retained under the original no_conflict CLI name."""
 def decide(self,i,j,f,share):
    key,r,_=self.local[i,j,f]
    if r:return r,[],'local'
    own=self.bank['entries'][i]['identity']
    donors=[(u,v) for h,(u,v) in self.evidence[key].items() if h!=own and v]
    if not donors:return ID,[],'none'
    chosen,count=sorted(Counter(r for _,r in donors).items(),key=lambda x:(-x[1],repr(x[0])))[0]
    if count<2:return ID,[],'low_support'
    return chosen,[u for u,r in donors if r==chosen],'plurality'


def notes(g,bank,a):
 # Probe unreferred fields via the field graph's existing key and leave-one-out decision.
 # No new witness reads, no mutation of the evidence index.
 rules=defaultdict(list)
 for i,e in bank['entries'].items():
    if i not in a:continue
    for j,s in enumerate(e['slots']):
        t=s['table'];u,_,_=g.cat.access(t)
        for f in cols(bank['schema'][t]):
            if f in s['fields']:continue
            path=g.cat.field(t,f)
            if not path or (t,f,path) not in g.nodes:continue
            v,y,k,p=path
            g.local[i,j,f]=((t,f,path),None,0)
            try:r,donors,reason=g.decide(i,j,f,True)
            finally:del g.local[i,j,f]
            if r==ID and not k and y==f:continue
            expr=g.cat.sql(r,q(v)+'.'+q(y))
            note=q(t)+'.'+q(f)+' = '+expr
            if k:note+=' via '+q(u)+'.'+q(k)+' = '+q(v)+'.'+q(p)
            if '*/' in note or '/*' in note:continue
            if not any(m['text']==note for m in rules[i]):
                rules[i].append(dict(text=note,kind=r[0] if r!=ID else 'path',reason=reason,donors=donors))
 return rules
def prune(g,bank,b,trace):
 # Keep table-scope decisions, count role included as in B. Render only needed outputs/joins.
 d={};fallback=[]
 for i,e in bank['entries'].items():
    if i not in b:continue
    log=[];text=e['parts'][0]
    for j,s in enumerate(e['slots']):
        projected=dict(s,fields={f:['output'] for f in s['fields']})
        text+=g.source(i,j,projected,True,log)+e['parts'][j+1]
    wanted=[r for r in trace[i]['trace'] if 'field' not in r or r['field'] in e['slots'][r['slot']]['fields']]
    assert log==wanted
    try:g.db.execute('EXPLAIN '+text);d[i]=text
    except Exception:fallback.append(i);d[i]=b[i]
 return d,fallback
