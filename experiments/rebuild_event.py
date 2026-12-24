"""Rebuild event snapshots from spec.json and optionally re-verify the labels.

Each event folder receives after.sqlite, plus before.sqlite when the operator
also edits the pre-change state (R1, A1). Otherwise snapshot.json points
"before" at the original BIRD database.
"""

import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
import sys
import tempfile

from build_events import materialize
from sql_utils import equivalent
from migrations.db import connect, run
from migrations.operators import OPERATORS


def source_path(spec, bird):
    for split in ("dev", "train"):
        path = bird / f"{split}_databases" / spec["db_id"] / f"{spec['db_id']}.sqlite"
        if path.is_file():
            return path
    raise FileNotFoundError(f"{spec['db_id']} is in neither dev_databases nor train_databases")


def rebuild(spec, bird, folder):
    source = source_path(spec, bird)
    folder.mkdir(parents=True, exist_ok=True)
    op = OPERATORS[spec["operator"]]
    if spec.get("transfer") in ("B1", "S1"):
        from quality import operator
        op = operator(spec["operator"])
    before, after, _ = materialize(op, spec["target"], source, folder)
    info = {"event_id": spec["event_id"], "before": str(before), "after": str(after)}
    (folder / "snapshot.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return before, after


def verify(spec, records, before, after, original):
    """Recompute each usable label on the rebuilt snapshots. Return mismatches."""
    op = OPERATORS[spec["operator"]]
    reference = original if op.reference == "original" else before
    problems = []
    with closing(connect(reference)) as pre, closing(connect(after)) as post:
        for r in records:
            if r["status"] == "excluded":
                continue
            ref, _, ref_error = run(pre, r["before_sql"])
            if r["status"] == "control":
                if op.changes_before:
                    rows, _, error = run(post, r["before_sql"])
                    if ref_error or error or not equivalent(ref, rows, r["before_sql"]):
                        problems.append((r["question_id"], "control answer differs"))
                continue
            gold, _, gold_error = run(post, r["after_sql"])
            stale, _, stale_error = run(post, r["before_sql"])
            if ref_error or gold_error:
                problems.append((r["question_id"], f"error: {ref_error or gold_error}"))
                continue
            if op.preserves_semantics and not equivalent(ref, gold, r["after_sql"]):
                problems.append((r["question_id"], "gold differs from original answer"))
            outcome = ("execution_error" if stale_error else
                       "same_result" if equivalent(stale, gold, r["after_sql"]) else "silent_error")
            if outcome != r["outcome"]:
                problems.append((r["question_id"], f"outcome {outcome} != {r['outcome']}"))
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bird", type=Path, required=True, help="BIRD dev directory")
    parser.add_argument("--events", type=Path, required=True, help="build_events.py output")
    parser.add_argument("--out", type=Path, help="Keep snapshots here (default: verify in a temp dir)")
    parser.add_argument("--verify", action="store_true", help="Recompute labels on the rebuilt snapshots")
    parser.add_argument("event_ids", nargs="*", help="Event ids (default: all)")
    args = parser.parse_args()
    if not args.out and not args.verify:
        parser.error("Pass --out to keep snapshots, --verify to check them, or both")

    bird, events = args.bird.resolve(), args.events.resolve()
    index = json.loads((events / "index.json").read_text(encoding="utf-8"))
    names = args.event_ids or sorted(index)
    unknown = [n for n in names if n not in index]
    if unknown:
        parser.error(f"Unknown events: {unknown}")

    failed = 0
    for name in names:
        folder = events / "events" / name
        spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
        temp = None if args.out else tempfile.mkdtemp(dir=events, prefix=".rebuild-")
        target = args.out.resolve() / name if args.out else Path(temp)
        try:
            before, after = rebuild(spec, bird, target)
            if args.verify:
                records = json.loads((folder / "questions.json").read_text(encoding="utf-8"))
                problems = verify(spec, records, before, after, source_path(spec, bird))
                failed += bool(problems)
                status = "ok" if not problems else f"{len(problems)} mismatches {problems[:3]}"
                print(f"{name}: {status}", file=sys.stderr)
            else:
                print(f"{name}: {target}", file=sys.stderr)
        finally:
            if temp:
                shutil.rmtree(temp)
    if failed:
        sys.exit(f"{failed} events failed verification")


if __name__ == "__main__":
    main()
