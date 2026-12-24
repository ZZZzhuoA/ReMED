"""Reconstruct an already selected BIRD or Spider single-step transfer event."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import tempfile

from build_chains import instability
from build_events import load_context, classify_questions, event_id, materialize, write_json
from migrations.db import connect, run
from quality import operator, schema_names, strict_group, verify_merge_overlap
from sql_utils import equivalent

CONFIG = Path(__file__).resolve().parents[1] / "configs/transfer.json"


def generate(source, cohort, cid, out, original_events=None):
    members = json.loads(CONFIG.read_text(encoding="utf8"))[cohort][cid]
    db = members["db"]
    key = cid.split("__")[1]
    op = operator(key)
    split = "dev" if cohort == "B1" else "train"
    path = source / (split + "_databases") / db / (db + ".sqlite")
    data = json.loads((source / (split + ".json")).read_text(encoding="utf-8-sig"))
    for i, row in enumerate(data):
        row.setdefault("question_id", i)
    ctx = load_context(db, path, [q for q in data if q["db_id"] == db], op.min_coverage or 3)
    with closing(connect(path)) as conn:
        names = schema_names(conn)
        for q in ctx.questions:
            q.split = "warmup" if int(strict_group(q.sql, names)[:8], 16) % 3 == 0 else "eval"
        if cohort == "B1":
            if original_events is None:
                raise ValueError("B1 requires --original-events from the Dev diagnostic")
            original = original_events / "events" / cid / "spec.json"
            spec = json.loads(original.read_text(encoding="utf8"))
            if (spec["event_id"], spec["operator"], spec["db_id"]) != (cid, key, db):
                raise ValueError("Original specification differs")
            target = spec["target"]
        else:
            choices = [t for t in op.candidates(ctx, conn) if event_id(db, op, t) == cid]
            if len(choices) != 1:
                raise ValueError("A unique frozen target could not be reconstructed")
            target = choices[0]
    retained = []
    with tempfile.TemporaryDirectory() as tmp:
        before, after, note = materialize(op, target, path, Path(tmp))
        if key == "S5":
            verify_merge_overlap(path, after, target)
        with closing(connect(before)) as pre, closing(connect(after)) as post, closing(connect(path)) as src:
            logical = src if key in {"S5", "A1"} else pre
            rows = classify_questions(ctx, op, target, before, post)
            for row in rows:
                if row["status"] == "excluded":
                    continue
                sql, gold = row["before_sql"], row["after_sql"]
                if instability(pre, sql) or (logical is not pre and instability(logical, sql)):
                    continue
                _, _, e1 = run(pre, sql)
                ref, _, e2 = run(logical, sql)
                answer, _, e3 = run(post, gold)
                if not (e1 or e2 or e3) and equivalent(ref, answer, gold):
                    retained.append(row)
    histories = [r for r in retained if r["split"] == "warmup"]
    tests = {str(r["question_id"]): r for r in retained if r["split"] == "eval"}
    if {str(r["question_id"]) for r in histories} != set(members["history"]):
        raise ValueError("Historical membership differs from the frozen transfer cohort")
    if not set(members["tests"]).issubset(tests):
        raise ValueError("One or more transfer questions are unavailable")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "spec.json", dict(event_id=cid, db_id=db, target=target,
                                       after_catalog=note, transfer=cohort, **op.spec()))
    write_json(out / "questions.json", histories + [tests[q] for q in members["tests"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--cohort", choices=("B1", "S1"), required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--original-events", type=Path)
    args = p.parse_args()
    generate(args.source, args.cohort, args.id, args.out, args.original_events)
