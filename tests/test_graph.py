from remed.graph import *
from remed.observations import capture
import tempfile
from pathlib import Path
def load(sql):
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'sample.sqlite'
        d=sqlite3.connect(p);d.executescript(sql);d.commit()
        profile=capture(p);d.close()
        return profile
def main():
    before='CREATE TABLE orders(id INTEGER PRIMARY KEY, cost REAL, kind TEXT, name TEXT);'
    old=load(before+"INSERT INTO orders VALUES(1,3,'sale','a'),(2,7,'sale','b'),(3,11,'ret','c');")
    ddl="""CREATE TABLE orders(id INTEGER PRIMARY KEY, cost REAL, kind TEXT, is_deleted INTEGER DEFAULT 0);
CREATE TABLE detail(id INTEGER PRIMARY KEY REFERENCES orders(id),name TEXT);
CREATE TABLE kinds(code TEXT PRIMARY KEY,label TEXT);"""
    data=ddl+"""INSERT INTO orders VALUES(1,300,'s',0),(2,700,'s',0),(3,1100,'r',0),(4,900,'r',1);
INSERT INTO detail VALUES(1,'a'),(2,'b'),(3,'c');
INSERT INTO kinds VALUES('s','sale'),('r','ret');"""
    cur=load(data)
    sqls={'a':'SELECT SUM(cost) FROM orders','b':'SELECT MAX(cost) FROM orders','c':"SELECT AVG(cost) FROM orders WHERE kind='ret'",'d':'SELECT kind,name FROM orders ORDER BY id','e':'SELECT COUNT(*) FROM orders','f':'SELECT x.name FROM orders x JOIN orders y ON x.id=y.id WHERE y.id=3','g':'SELECT * FROM orders WHERE id=1','h':'WITH s AS (SELECT cost FROM orders) SELECT sum(cost) FROM s'}
    bank=write_history(old,sqls)
    assert not bank['unsupported'],bank['unsupported']
    g=Graph('test',bank,cur,ddl);local,_=g.apply(False);shared,info=g.apply()
    db=sqlite3.connect(':memory:');db.executescript(data)
    def run(k,pool=shared):return db.execute(pool[k]).fetchall()
    assert run('a')==[(21.0,)]
    assert run('b')==[(11.0,)]
    assert run('d')==[('sale','a'),('sale','b'),('ret','c')]
    assert run('e')==[(3,)] and run('f')==[('c',)]
    assert run('h')==[(21.0,)]
    assert local['c']!=shared['c'] and run('c')==[(11.0,)],info['c']
    assert run('g')==[(1,3.0,'sale','a')]
    assert shared==g.apply()[0]
    key,_,pairs=g.local['c',0,'cost']
    assert g.decide('c',0,'cost',True)[2]=='shared'
    g.evidence[key]['other']=('z',ID,[(1,1)],())
    assert g.decide('c',0,'cost',True)[0]==ID
    for k in list(g.evidence[key]):
        u,r,p,ctx=g.evidence[key][k]
        if r!=ID:g.evidence[key][k]=(u,r,p,(('kind','ret'),))
    assert g.decide('c',0,'cost',True)[2]=='context_split'
    g.local['c',0,'cost']=(key,None,[(10,500)])
    assert g.decide('c',0,'cost',True)[2]=='local_veto'
    g.close()
    db.close()
import unittest


class GraphTests(unittest.TestCase):
    def test_archived_graph(self):
        main()


if __name__ == "__main__":
    unittest.main()
