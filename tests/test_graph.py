import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from remed import capture, maintain, write_history
from remed.graph import Graph, ID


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
    g=Graph(bank,cur,ddl);local,_=g.apply(False);shared,info=g.apply()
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
    assert g.decide('c',0,'cost',True)[2]=='agreed'
    g.close()
    db.close()


class GraphTests(unittest.TestCase):
    def test_interface_reconstruction(self):
        main()


class ConsensusTests(unittest.TestCase):
    ddl = "CREATE TABLE orders(id INTEGER PRIMARY KEY, cost REAL, kind TEXT);"
    donors = {"a": "SELECT SUM(cost) FROM orders WHERE kind='sale'",
              "b": "SELECT MAX(cost) FROM orders WHERE kind='sale'"}

    @classmethod
    def setUpClass(cls):
        cls.old = load(cls.ddl + """INSERT INTO orders VALUES
            (1,3,'sale'), (2,7,'sale'), (3,11,'return'), (4,1,'fee'), (5,2,'fee');""")
        cls.current = load(cls.ddl + """INSERT INTO orders VALUES
            (1,300,'sale'), (2,700,'sale'), (3,550,'return'), (4,1,'fee'), (5,2,'fee');""")

    def test_unconfirmed_pairs_do_not_veto_or_propagate(self):
        # Each return query has just one observation and cannot confirm a rule.
        sqls = dict(self.donors, c="SELECT AVG(cost) FROM orders WHERE kind='return'",
                    d="SELECT MIN(cost) FROM orders WHERE kind='return'",
                    e="SELECT COUNT(*) FROM orders")
        bank = write_history(self.old, sqls)
        _, audit = maintain(bank, self.current, self.ddl)
        donors = sorted(bank["entries"][i]["identity"] for i in ("a", "b"))
        for i in ("c", "d", "e"):
            field = next(t for t in audit["trace"][i]["trace"] if t.get("field") == "cost")
            self.assertEqual(field["n"], 0 if i == "e" else 1)
            self.assertEqual(field["rule"], ("ratio", 100))
            self.assertEqual(field["donors"], donors)
            self.assertEqual(field["reason"], "agreed")

    def test_identity_counts_and_local_decisions_take_precedence(self):
        sqls = dict(self.donors, fee="SELECT MIN(cost) FROM orders WHERE kind='fee'",
                    target="SELECT AVG(cost) FROM orders WHERE kind='return'")
        bank = write_history(self.old, sqls)
        with closing(Graph(bank, self.current, self.ddl)) as graph:
            self.assertEqual(graph.decide("fee", 0, "cost", True), (ID, [], "local"))
            self.assertEqual(graph.decide("a", 0, "cost", True)[0], ("ratio", 100))
            self.assertEqual(graph.decide("target", 0, "cost", True), (ID, [], "disagree"))
            self.assertEqual(graph.decide("target", 0, "cost", False), (ID, [], "off"))

    def test_matching_predicate_cannot_override_disagreement(self):
        sqls = dict(self.donors, fee="SELECT MIN(cost) FROM orders WHERE kind='fee'",
                    target="SELECT AVG(cost) FROM orders WHERE kind='sale'")
        bank = write_history(self.old, sqls)
        slot = bank["entries"]["target"]["slots"][0]
        slot["witnesses"] = slot["witnesses"][:1]
        with closing(Graph(bank, self.current, self.ddl)) as graph:
            self.assertEqual(graph.decide("target", 0, "cost", True), (ID, [], "disagree"))
        # Plurality would adopt the two sale queries' rule despite the fee query.
        _, audit = maintain(bank, self.current, self.ddl, variant="no_conflict")
        field = next(t for t in audit["trace"]["target"]["trace"] if t.get("field") == "cost")
        self.assertEqual(field["reason"], "plurality")
        self.assertEqual(field["rule"], ("ratio", 100))

    def test_unanimous_identity_keeps_original_values(self):
        sqls = {"a": "SELECT MIN(cost) FROM orders WHERE kind='fee'",
                "b": "SELECT MAX(cost) FROM orders WHERE kind='fee'",
                "target": "SELECT AVG(cost) FROM orders WHERE kind='return'"}
        with closing(Graph(write_history(self.old, sqls), self.current, self.ddl)) as graph:
            self.assertEqual(graph.decide("target", 0, "cost", True), (ID, [], "identity"))

    def test_distinct_sql_support_excludes_duplicates_and_self_joins(self):
        statement = ("SELECT x.cost, y.cost FROM orders x JOIN orders y ON x.id=y.id "
                     "WHERE x.kind='sale' AND y.kind='sale'")
        sqls = {"a": statement, "duplicate": statement,
                "target": "SELECT AVG(cost) FROM orders WHERE kind='return'"}
        bank = write_history(self.old, sqls)
        with closing(Graph(bank, self.current, self.ddl)) as graph:
            self.assertEqual(graph.decide("target", 0, "cost", True), (ID, [], "low_support"))

    def test_recipient_cannot_use_its_own_other_alias(self):
        sqls = {"donor": self.donors["a"],
                "target": ("SELECT x.cost, y.cost FROM orders x CROSS JOIN orders y "
                           "WHERE x.kind='return' AND y.kind='sale'")}
        bank = write_history(self.old, sqls)
        with closing(Graph(bank, self.current, self.ddl)) as graph:
            self.assertEqual(graph.decide("target", 1, "cost", True)[0], ("ratio", 100))
            self.assertEqual(graph.decide("target", 0, "cost", True), (ID, [], "low_support"))


if __name__ == "__main__":
    unittest.main()
