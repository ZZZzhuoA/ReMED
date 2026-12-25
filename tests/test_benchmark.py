"""End-to-end construction with synthetic SQLite inputs and a real template split."""
from contextlib import closing, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from demo import demo
from evaluate import score
from prepare_case import ROOT, prepare, read, sha
from migrations.db import run
from migrations.operators import OPERATORS
from run_dail_sql import grade
from sql_utils import equivalent
from spider import convert


def build_fixture(bird):
    db_id = "store"
    dbfile = bird / "train_databases" / db_id / "store.sqlite"
    dbfile.parent.mkdir(parents=True)
    questions = []
    with closing(sqlite3.connect(dbfile)) as db:
        for table in ("orders", "returns_log", "items", "refunds"):
            db.execute(f"CREATE TABLE {table}(id INTEGER PRIMARY KEY, kind TEXT, amount REAL)")
            db.executemany(f"INSERT INTO {table} VALUES (?,?,?)",
                           [(i, "regular" if i % 3 else "premium", i + 0.25) for i in range(1, 245)])
            for agg in ("SUM(amount)", "MAX(amount)", "MIN(amount)", "AVG(amount)", "COUNT(*)",
                        "COUNT(id)", "COUNT(amount)", "SUM(id)", "MIN(id)", "MAX(id)",
                        "AVG(id)", "COUNT(DISTINCT amount)", "MAX(amount)-MIN(amount)",
                        "SUM(amount)+1", "SUM(amount)/COUNT(*)", "COUNT(kind)"):
                questions.append(dict(db_id=db_id, question_id=len(questions),
                                      question=f"Compute {agg} for premium entries in {table}",
                                      SQL=f"SELECT {agg} FROM {table} WHERE kind='premium'"))
        db.commit()
    (bird / "train.json").write_text(json.dumps(questions), encoding="utf8")
    return dbfile


def cli(name, *args):
    res = subprocess.run([sys.executable, str(ROOT / "experiments" / name), *map(str, args)],
                         capture_output=True, encoding="utf-8")
    if res.returncode:
        raise AssertionError(res.stdout + res.stderr)


class BenchmarkTests(unittest.TestCase):
    def test_dependency_sharing(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            demo(Path(tmp))

    def test_operators(self):
        mapping = read(ROOT / "configs/operator_id_mapping.json")["operators"]
        self.assertEqual({r["legacy_operator_id"] for r in mapping}, set(OPERATORS))
        self.assertEqual(len({r["paper_operator_id"] for r in mapping}), 15)

    def test_sql_scoring(self):
        rows = [(1,), (1,), (2,)]
        self.assertFalse(equivalent(rows, rows[1:], "SELECT a FROM t"))
        self.assertTrue(equivalent(rows, rows[::-1], "SELECT a FROM t"))
        self.assertFalse(equivalent(rows, rows[::-1], "SELECT a FROM t ORDER BY a"))
        with closing(sqlite3.connect(":memory:")) as db:
            obj = dict(question_id=0, gold="SELECT 1", stale_sql="SELECT 2")
            for candidate, label in [("SELECT 2", "silent_error"), ("SELECT 1", "correct"),
                                     ("SELECT missing", "execution_error")]:
                self.assertEqual(grade(db, obj, candidate)["label"], label)
            self.assertIsNotNone(run(db, "CREATE TABLE denied(x)")[2])

    def test_single_and_growth(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            bird = root / "bird"
            original = build_fixture(bird)
            initial = sha(original)
            single = root / "single"
            cli("build_events.py", "--bird", bird, "--split", "train", "--out", single,
                "--ops", "D1", "--per-op", "1")
            event = next((single / "events").iterdir())
            cli("rebuild_event.py", "--bird", bird, "--events", single, "--verify")
            dest = root / "example"
            prepare(event, bird, dest, joint_inputs=True)
            history = read(dest / "history.json")
            for record in read(dest / "conflicts.json"):
                self.assertIn(record["question_id"], history)
                self.assertNotIn("gold_sql", record)
            self.assertTrue(read(dest / "rewrites.json")["remed"])
            self.assertTrue(set(read(dest / "history.json")).isdisjoint(read(dest / "questions.json")))
            questions = read(bird / "train.json")
            questions.append(dict(db_id="store", question_id=999, question="Today?",
                                  SQL="SELECT date('now') FROM orders LIMIT 1"))
            (bird / "train.json").write_text(json.dumps(questions), encoding="utf8")
            chains = root / "chains"
            cli("build_chains.py", "--bird", bird, "--dbs", "store", "--out", chains,
                "--length", "3", "--per-kind", "1", "--kinds", "independent")
            chain = chains / "chains" / "store__independent__0"
            self.assertEqual(len(read(chain / "spec.json")["steps"]), 3)
            self.assertNotIn(999, {r["question_id"] for r in read(chain / "questions.json")})
            prepare(chain, bird, root / "step3", step=3, joint_inputs=True, snapshot_controls=True)
            initial_case = root / "step3" / "initial"
            meta = read(initial_case / "case.json")
            self.assertEqual(meta["replay"], sha(initial_case / "growth.sqlite"))
            self.assertEqual(read(initial_case / "questions.json"), read(root / "step3" / "questions.json"))
            refs = read(initial_case / "references.json")
            predictions = {q: {"none": ref["gold"], "stale": ref["gold"]} for q, ref in refs.items()}
            (initial_case / "predictions.json").write_text(json.dumps(predictions), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "growth database"):
                score(initial_case, "incorrect")
            score(initial_case, meta["replay"])
            labels = read(initial_case / "scores.json")
            self.assertEqual(set(labels), set(refs))
            for row in labels.values():
                self.assertEqual(set(row), {"L0_none", "L0_valid", "L3_none", "L3_valid"})
                self.assertEqual(set(row.values()), {"correct"})
            for row in read(root / "step3" / "conflicts.json"):
                self.assertTrue({"gold", "gold_sql", "outcome"}.isdisjoint(row))
            with self.assertRaises(ValueError):
                prepare(chain, bird, root / "mismatch", step=3, frozen=True)
            self.assertEqual(sha(original), initial)
            self.assertTrue(read(root / "step3" / "case.json")["growth"])

    def test_spider(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            bird = root / "bird"
            db = build_fixture(bird)
            (bird / "dev.json").write_bytes((bird / "train.json").read_bytes())
            dev = bird / "dev_databases/store/store.sqlite"
            dev.parent.mkdir(parents=True)
            dev.write_bytes(db.read_bytes())
            src = root / "spider"
            test = src / "database/weather/weather.sqlite"
            test.parent.mkdir(parents=True)
            with closing(sqlite3.connect(test)) as handle:
                handle.execute("CREATE TABLE forecast(day TEXT)")
            (src / "tables.json").write_text('[{"db_id":"weather"}]')
            (src / "dev.json").write_text("[]")
            (src / "train_spider.json").write_text(json.dumps([
                dict(db_id="weather", question="List dates", query="SELECT day FROM forecast")]))
            convert(src, bird, bird, root / "adapted")
            self.assertEqual(read(root / "adapted/train.json")[0]["question_id"], 1000000)
