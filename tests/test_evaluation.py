"""Offline integration tests. All model and retriever responses are local fixtures."""
import argparse
from contextlib import closing, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import evaluate
from demo import demo
from prepare_case import read, sha, write
from remed import capture, maintain, schema_sql, write_history
from change_memory_pilot import repair_joint


class EvaluationTests(unittest.TestCase):
    def test_variants(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)
            demo(path)
            bank = write_history(capture(path / "old.sqlite"), {
                "x": "SELECT sum(cost) FROM orders", "y": "SELECT max(cost) FROM orders",
                "z": "SELECT AVG(cost) FROM orders WHERE kind='return'"})
            snapshot = path / "now.sqlite"
            original = json.dumps(bank)
            for v in ("shared", "local", "remed", "no_witness", "no_conflict",
                      "table_pruned", "field_notes"):
                pool, _ = maintain(bank, capture(snapshot), schema_sql(snapshot), variant=v)
                with closing(sqlite3.connect(snapshot)) as db:
                    answer = db.execute(pool["z"]).fetchone()[0]
                self.assertEqual(answer, 1300 if v in ("local", "no_witness") else 13)
                self.assertEqual(json.dumps(bank), original)

    def test_joint_feedback(self):
        attempts = []
        def replies(messages, log):
            attempts.append(len(messages))
            return "Experience 1:\n" + chr(96)*3 + "sql\nSELECT " + str(len(attempts)) + "\n" + chr(96)*3
        with closing(sqlite3.connect(":memory:")) as db:
            row = dict(recorded=[(2,)], now=[(0,)], now_error=None, sql="SELECT 0", question="Count?")
            answer = repair_joint(replies, db, "", [row], 3, "chain")
            self.assertEqual(attempts, [2, 4])
            self.assertTrue(answer["memories"][0]["verified"])

    def test_request_and_grade(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)
            demo(path)
            source = path / "now.sqlite"
            source.rename(path / "current.sqlite")
            source = path / "current.sqlite"
            case = dict(cid="case", db="store", frozen=False, snapshot=sha(source))
            old = "SELECT SUM(cost) FROM orders"
            write(path / "history.json", {"1": {"question": "Total cost?", "sql": old}})
            write(path / "bank.json", write_history(capture(path / "old.sqlite"), {"1": old}))
            write(path / "questions.json", {"2": "How many orders?"})
            target = schema_sql(source) + "\n" + evaluate.START + "How many orders? */\nSELECT"
            stale = evaluate.PREFIX + evaluate.START + "Total cost? */\n" + old + evaluate.SEP + target
            native = dict(prompts=dict(none=target, stale=stale),
                          examples=dict(stale=[1]), question_id=2)
            args = argparse.Namespace(case=path, model=evaluate.DEFAULT_MODEL, arms=["none", "stale", "remed"],
                                      tables=None, dail=None)
            with patch.object(evaluate, "native_examples", return_value=[native]):
                evaluate.prompts(args, case)
            batch = read(path / "prompts.json")["jobs"]["2"]
            self.assertNotEqual(batch["stale"], batch["remed"])
            self.assertTrue(batch["remed"].endswith(target))
            with patch.object(evaluate, "request_completion",
                              return_value=("SELECT COUNT(*) FROM orders", {}, "stop")):
                evaluate.infer(args, case)
            write(path / "references.json", {"2": dict(question_id=2, gold="SELECT 4", stale_sql="SELECT 4")})
            evaluate.score(path)
            self.assertEqual(set(read(path / "scores.json")["2"].values()), {"correct"})
            self.assertEqual(set(read(path / "scores.json")["2"]), set(args.arms))
