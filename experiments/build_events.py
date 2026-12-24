"""Generate single-change schema/data migration events over BIRD databases.

For each (database, operator, target) the script applies the migration to
temporary snapshot copies, migrates every affected reference SQL, verifies the
result by execution and computes offline memory-exposure statistics.
Snapshots are discarded; spec.json is enough to rebuild them deterministically.
"""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sys
import tempfile
import time

import sqlglot

from sql_utils import equivalent, split_group
from existence_check import check as existence_check
from migrations.db import NotApplicable, connect, copy_database, run
from migrations.operators import OPERATORS, Context, Question, literal_values
from migrations.rewrite import UnsupportedSQL, base_tables
from repair_sql import columns_by_table
from runtime import Memory


STALE = {"execution_error", "silent_error"}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=list) + "\n",
                    encoding="utf-8")


def load_context(db_id, path, questions, min_coverage):
    records = []
    with closing(connect(path)) as db:
        schema = columns_by_table(db)
        for q in questions:
            rows, reads, error = run(db, q["SQL"])
            try:
                names = base_tables(q["SQL"])
            except (UnsupportedSQL, sqlglot.errors.SqlglotError):
                names = set()
            group = split_group(q["SQL"])
            records.append(Question(
                qid=q["question_id"], sql=q["SQL"], question=q["question"],
                evidence=q.get("evidence", ""), difficulty=q.get("difficulty", ""),
                split="warmup" if int(group[:8], 16) % 3 == 0 else "eval",
                rows=rows, reads=reads, error=error, tables=names,
                literals=literal_values(q["SQL"])))
    return Context(db_id, path, records, schema, min_coverage)


def mentions(question, target, op):
    text = question.evidence.casefold()
    names = [target.get("column_name") or target["table_name"]]
    if op.key == "D1":
        names += list(target["codes"])
    return any(name.casefold() in text for name in names)


def migrate_gold(op, q, target, schema, post, reference):
    reasons = []
    try:
        for form, sql in op.gold(q.sql, target, schema):
            rows, reads, error = run(post, sql)
            if error:
                reasons.append(f"{form}: gold execution error")
            elif op.preserves_semantics and not equivalent(reference, rows, sql):
                reasons.append(f"{form}: gold changed answer")
            elif op.key == "A1" and not any(t == target["new_table"] for t, _ in reads):
                reasons.append(f"{form}: gold did not read new table")
            else:
                return form, sql, rows, None
    except (UnsupportedSQL, sqlglot.errors.SqlglotError) as exc:
        reasons.append(f"unsupported: {exc}")
    return None, None, None, "; ".join(reasons) or "no gold candidate"


def classify_questions(ctx, op, target, before, post):
    records = []
    pre = connect(before) if op.changes_before else None
    try:
        for q in ctx.questions:
            entry = {"question_id": q.qid, "split": q.split, "question": q.question,
                     "evidence": q.evidence, "difficulty": q.difficulty, "before_sql": q.sql}
            records.append(entry)
            if q.error:
                entry.update(status="excluded", reason="original SQL error")
                continue
            before_rows, error = q.rows, None
            if pre is not None:
                before_rows, _, error = run(pre, q.sql)
                if error:
                    entry.update(status="excluded", reason="before snapshot error")
                    continue
            reference = q.rows if op.reference == "original" else before_rows
            if not op.touches(q, target):
                if op.changes_before:
                    after_rows, _, error = run(post, q.sql)
                    if error or not equivalent(reference, after_rows, q.sql):
                        entry.update(status="excluded", reason="non-target answer changed")
                        continue
                entry.update(status="control", after_sql=q.sql)
                continue
            form, gold_sql, gold_rows, reason = migrate_gold(
                op, q, target, ctx.schema, post, reference)
            if reason:
                entry.update(status="excluded", reason=reason)
                continue
            stale_rows, _, stale_error = run(post, q.sql)
            if stale_error:
                outcome = "execution_error"
            elif equivalent(stale_rows, gold_rows, gold_sql):
                outcome = "same_result"
            else:
                outcome = "silent_error"
            entry.update(status="touched", outcome=outcome, after_sql=gold_sql, gold_form=form,
                         stale_error=stale_error, evidence_mentions_target=mentions(q, target, op))
    finally:
        if pre is not None:
            pre.close()
    return records


def memory_stats(records, post, k):
    usable = [r for r in records if r["status"] != "excluded"]
    warmup = [r for r in usable if r["split"] == "warmup"]
    evals = [r for r in usable if r["split"] == "eval"]
    stale_ids = {r["question_id"] for r in warmup if r.get("outcome") in STALE}
    touched_ids = {r["question_id"] for r in warmup if r["status"] == "touched"}

    check = Counter()
    for r in warmup:
        flagged, reason = existence_check(post, r["before_sql"])
        r["existence_check"] = reason if flagged else None
        kind = r.get("outcome", "control") if r["status"] == "touched" else "control"
        check[(kind, flagged)] += 1

    exposure = Counter()
    examples = []
    if warmup:
        memory = Memory([{"question_id": r["question_id"], "question": r["question"]}
                         for r in warmup])
        for r in evals:
            hits = [m["question_id"] for m in memory.search(r["question"], k)]
            r["retrieved"] = hits
            stale = [h for h in hits if h in stale_ids]
            exposure["eval"] += 1
            exposure["retrieved_touched"] += bool(set(hits) & touched_ids)
            exposure["exposed_stale"] += bool(stale)
            susceptible = r.get("outcome") == "silent_error"
            exposure["susceptible"] += susceptible
            exposure["exposed_and_susceptible"] += bool(stale) and susceptible
            if stale and r["status"] == "touched" and len(examples) < 3:
                examples.append({"eval_question_id": r["question_id"], "memory_question_id": stale[0]})

    def rate(kind):
        hit, miss = check[(kind, True)], check[(kind, False)]
        return {"flagged": hit, "total": hit + miss}

    return {
        "warmup_items": len(warmup), "stale_memory_items": len(stale_ids),
        "touched_memory_items": len(touched_ids), **exposure,
        "existence_check": {kind: rate(kind) for kind in
                            ("execution_error", "silent_error", "same_result", "control")},
    }, examples


def materialize(op, target, source, folder):
    """Write after.sqlite (and before.sqlite if the operator edits it) into folder."""
    after = folder / "after.sqlite"
    before = folder / "before.sqlite" if op.changes_before else source
    copy_database(source, after)
    if op.changes_before:
        copy_database(source, before)
    note = op.migrate(target, before, after)
    with closing(connect(after)) as post:
        if post.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise NotApplicable("quick_check failed")
    return before, after, note


def build_event(ctx, op, target, workdir, k):
    with tempfile.TemporaryDirectory(dir=workdir, prefix=".event-") as temp:
        before, after, note = materialize(op, target, ctx.path, Path(temp))
        with closing(connect(after)) as post:
            records = classify_questions(ctx, op, target, before, post)
            stats, examples = memory_stats(records, post, k)
    return note, records, stats, examples


def event_id(db_id, op, target):
    parts = [db_id, op.key, target["table"]] + ([target["column"]] if "column" in target else [])
    return "__".join(p.replace(" ", "_") for p in parts)


def summarize(records):
    status = Counter(r["status"] for r in records)
    outcome = {split: dict(Counter(r["outcome"] for r in records
                                   if r["status"] == "touched" and r["split"] == split))
               for split in ("warmup", "eval")}
    reasons = Counter(r["reason"].split(":")[0] for r in records if r["status"] == "excluded")
    forms = Counter(r["gold_form"] for r in records if r["status"] == "touched")
    touched = [r for r in records if r["status"] == "touched"]
    return {"status": dict(status), "touched_outcomes": outcome,
            "excluded_reasons": dict(reasons), "gold_forms": dict(forms),
            "evidence_mentions_target": sum(r["evidence_mentions_target"] for r in touched)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bird", type=Path, required=True,
                        help="BIRD directory with {split}.json and {split}_databases")
    parser.add_argument("--split", choices=("dev", "train"), default="dev")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dbs", nargs="*", help="Database ids (default: all)")
    parser.add_argument("--ops", nargs="*", default=list(OPERATORS), choices=list(OPERATORS))
    parser.add_argument("--per-op", type=int, default=2, help="Events per operator and database")
    parser.add_argument("--min-coverage", type=int, default=3,
                        help="Minimum affected questions in each of warmup and eval")
    parser.add_argument("-k", type=int, default=3, help="Memory items retrieved per question")
    args = parser.parse_args()

    bird, out = args.bird.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    questions = json.loads((bird / f"{args.split}.json").read_text(encoding="utf-8-sig"))
    for i, q in enumerate(questions):
        q.setdefault("question_id", i)
    db_ids = args.dbs or sorted({q["db_id"] for q in questions})
    index_path = out / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}

    for db_id in db_ids:
        path = bird / f"{args.split}_databases" / db_id / f"{db_id}.sqlite"
        started = time.monotonic()
        ctx = load_context(db_id, path, [q for q in questions if q["db_id"] == db_id],
                           args.min_coverage)
        print(f"[{db_id}] loaded {len(ctx.questions)} questions "
              f"in {time.monotonic() - started:.0f}s", file=sys.stderr)
        for key in args.ops:
            op = OPERATORS[key]
            ctx.min_coverage = op.min_coverage or args.min_coverage
            with closing(connect(path)) as db:
                candidates = op.candidates(ctx, db)
            made, used_tables = 0, set()
            for target in candidates:
                if made >= (op.per_db or args.per_op):
                    break
                if target["table"] in used_tables:
                    continue
                name = event_id(db_id, op, target)
                try:
                    note, records, stats, examples = build_event(ctx, op, target, out, args.k)
                except NotApplicable as exc:
                    print(f"  skip {name}: {exc}", file=sys.stderr)
                    continue
                summary = summarize(records)
                if not any(summary["touched_outcomes"].values()):
                    print(f"  skip {name}: no verified affected question", file=sys.stderr)
                    continue
                folder = out / "events" / name
                folder.mkdir(parents=True, exist_ok=True)
                spec = {"event_id": name, "db_id": db_id, **op.spec(),
                        "target": target, "after_catalog": note}
                write_json(folder / "spec.json", spec)
                write_json(folder / "questions.json", records)
                by_id = {r["question_id"]: r for r in records}
                shown = [{"eval": {k: by_id[e["eval_question_id"]][k] for k in
                                   ("question", "before_sql", "after_sql", "outcome")},
                          "stale_memory": {k: by_id[e["memory_question_id"]][k] for k in
                                           ("question", "before_sql", "outcome")}}
                         for e in examples]
                index[name] = {**spec, "summary": summary, "memory": stats, "examples": shown}
                write_json(index_path, index)
                made += 1
                used_tables.add(target["table"])
                print(f"  {name}: {summary['touched_outcomes']} "
                      f"exposed={stats.get('exposed_stale', 0)}/{stats.get('eval', 0)}",
                      file=sys.stderr)


if __name__ == "__main__":
    main()
