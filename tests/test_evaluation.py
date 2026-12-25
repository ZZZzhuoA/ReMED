"""Offline integration tests. All model and retriever responses are local fixtures."""
import argparse
from contextlib import closing, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

import evaluate
from demo import demo
from prepare_case import read, sha, write
from remed import capture, maintain, schema_sql, write_history
from joint_repair import repair_joint


class EvaluationTests(unittest.TestCase):
    def test_holdout_uses_consensus_fingerprints(self):
        original = read(evaluate.ROOT / "configs/holdout_request_hashes.json")
        current = read(evaluate.ROOT / "configs/holdout_consensus.json")["cases"]
        self.assertEqual(set(current), set(original))
        self.assertEqual(len(current), 264)
        for cid, hashes in current.items():
            self.assertEqual(set(hashes), {"remed", "shared", "field_notes"})
        cid = "simpson_episodes__stacked__0"
        expected = evaluate.frozen_hashes(cid)
        self.assertNotEqual(expected["remed"], original[cid]["table_scope"])
        self.assertEqual(expected["stale"], original[cid]["stale"])
        for arm, fingerprint in current[cid].items():
            self.assertEqual(expected[arm], fingerprint)

    def test_missing_consensus_pin_cannot_fall_back_to_old_hash(self):
        original = {"x": {"shared": "legacy"}}
        manifest = {"policy": evaluate.SHARING_POLICY, "cases": {"x": {"remed": "new"}}}
        with patch.object(evaluate, "read", side_effect=[original, manifest]):
            with self.assertRaisesRegex(ValueError, "fingerprints"):
                evaluate.frozen_hashes("x")

    def test_reject_legacy_prompt_batches_only_for_changed_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for arm in ("remed", "shared", "field_notes", "table_pruned"):
                batch = {"jobs": {"q": {arm: "old"}}}
                with patch.object(evaluate, "read", return_value=batch):
                    with self.assertRaisesRegex(ValueError, "Rebuild prompts"):
                        evaluate.read_batch(folder)
            batch = {"jobs": {"q": {"local": "old", "stale": "old"}}}
            write(folder / "prompts.json", batch)
            self.assertEqual(evaluate.read_batch(folder), batch)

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

    def test_joint_request_budget(self):
        args = argparse.Namespace()
        reply = "<think>reasoning</think> SELECT 1"
        with patch.object(evaluate, "request_completion", return_value=(reply, {}, "stop")) as ask:
            self.assertEqual(evaluate.client(args, "qwen", joint=True)([]), "SELECT 1")
            self.assertEqual(evaluate.client(args, "qwen")([]), reply)
            self.assertEqual([call.args[-1] for call in ask.call_args_list], [8192, 4096])

    def test_joint_feedback(self):
        attempts = []
        def replies(messages):
            attempts.append(len(messages))
            return "Experience 1:\n" + chr(96)*3 + "sql\nSELECT " + str(len(attempts)) + "\n" + chr(96)*3
        with closing(sqlite3.connect(":memory:")) as db:
            row = dict(recorded=[(2,)], now=[(0,)], now_error=None, sql="SELECT 0", question="Count?")
            answer = repair_joint(replies, db, "", [row], 3)
            self.assertEqual(attempts, [2, 4])
            self.assertTrue(answer["memories"][0]["verified"])

    def test_joint_stops_on_repeated_sql_after_row_growth(self):
        attempts = []

        def replies(messages):
            attempts.append(len(messages))
            return "Experience 1:\n```sql\nSELECT COUNT(*) FROM items\n```"

        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("CREATE TABLE items(id INTEGER); INSERT INTO items VALUES (1), (2);")
            row = dict(recorded=[(1,)], now=[(2,)], now_error=None,
                       sql="SELECT COUNT(*) FROM items", question="How many items?")
            answer = repair_joint(replies, db, "", [row], 3)
        self.assertEqual(attempts, [2, 4])
        self.assertEqual(answer["memories"], [{"sql": row["sql"], "verified": False}])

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
            args = argparse.Namespace(case=path, model=evaluate.DEFAULT_MODEL, tables=None, dail=None,
                                      arms=["none", "stale", "remed", "shared", "field_notes"],
                                      tokenizer="test.json")
            tokens = Mock()
            tokens.Tokenizer.from_file.return_value.encode.side_effect = (
                lambda text, **kw: argparse.Namespace(ids=list(text)))
            with patch.object(evaluate, "native_examples", return_value=[native]), \
                 patch.dict("sys.modules", tokenizers=tokens), \
                 patch.object(evaluate, "maintain", wraps=maintain) as calls:
                evaluate.prompts(args, case)
            self.assertCountEqual([c.kwargs["variant"] for c in calls.call_args_list],
                                  ["field_notes", "remed"])
            saved = read(path / "prompts.json")
            self.assertEqual(saved["sharing_policy"], evaluate.SHARING_POLICY)
            batch = saved["jobs"]["2"]
            self.assertEqual(set(batch), set(args.arms))
            self.assertNotEqual(batch["stale"], batch["remed"])
            self.assertTrue(batch["remed"].endswith(target))
            with patch.object(evaluate, "request_completion",
                              return_value=("SELECT COUNT(*) FROM orders", {}, "stop")):
                evaluate.infer(args, case)
            write(path / "references.json", {"2": dict(question_id=2, gold="SELECT 4", stale_sql="SELECT 4")})
            evaluate.score(path)
            self.assertEqual(set(read(path / "scores.json")["2"].values()), {"correct"})
            self.assertEqual(set(read(path / "scores.json")["2"]), set(args.arms))
