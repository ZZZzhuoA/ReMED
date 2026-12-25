"""Materialize one single event or a chain prefix and prepare ReMED offline."""
import argparse
import base64
import csv
import hashlib
import json
import sys
import tempfile
from contextlib import closing, nullcontext
from pathlib import Path
from shutil import copyfile

from remed import capture, maintain, schema_sql, write_history

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments"))
from build_chains import growth_snapshots, usable_chain
from chain_snapshots import chain_memories, snapshots
from migrations.db import connect, run
from rebuild_event import rebuild, source_path
from sql_utils import equivalent, split_group


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze_check(cid, memories, tests, snapshot):
    """Never silently drop members to make a rerun agree with the reported cohort."""
    cfg = ROOT / "configs"
    with (cfg / "holdout_members.csv").open(encoding="utf8") as f:
        ranks = {r["q"]: r["ranking"].split("|") for r in csv.DictReader(f) if r["chain"] == cid}
    if set(tests) != set(ranks) or not ranks:
        raise ValueError(f"{cid}: test IDs differ from the frozen cohort")
    if set(memories) != set(read(cfg / "holdout_histories.json")[cid]):
        raise ValueError(f"{cid}: history IDs differ from the frozen cohort")
    if snapshot != read(cfg / "holdout_snapshots.json")[cid]:
        raise ValueError(f"{cid}: current SQLite bytes differ from the recorded snapshot")
    return ranks


def project(items):
    result = {}
    for item in items:
        qid = str(item["question_id"])
        if qid in result:
            raise ValueError("Duplicate source question ID")
        result[qid] = {"question": item["question"], "sql": item["sql"],
                       "gold_sql": item["gold_sql"]}
    return result


def save_conflicts(scratch, conflicts):
    def encode(value):
        if isinstance(value, bytes):
            return {"_blob": base64.b64encode(value).decode()}
        raise TypeError(type(value).__name__)
    (scratch / "conflicts.json").write_text(
        json.dumps(conflicts, default=encode), encoding="utf-8")


def single(folder, bird, scratch, joint_inputs):
    spec = read(folder / "spec.json")
    old, current = rebuild(spec, bird, scratch)
    rows = read(folder / "questions.json")

    def side(name):
        return project(dict(question_id=r["question_id"], question=r["question"],
                            sql=r["before_sql"], gold_sql=r["after_sql"]) for r in rows
                       if r["status"] != "excluded" and r["split"] == name)
    history = side("warmup")
    if joint_inputs:
        conflicts = []
        with closing(connect(old)) as pre, closing(connect(current)) as post:
            for qid, item in history.items():
                sql = item["sql"]
                recorded, _, error = run(pre, sql)
                if error:
                    raise ValueError(f"Cannot replay historical SQL for {qid}: {error}")
                now, _, error = run(post, sql)
                if error or not equivalent(recorded, now, sql):
                    conflicts.append(dict(question_id=qid, question=item["question"], sql=sql,
                                          recorded=recorded, now=now, now_error=error))
        save_conflicts(scratch, conflicts)
    return spec["event_id"], old, current, history, side("eval")


def chain(folder, bird, scratch, step, growth, joint_inputs):
    spec, state, _ = usable_chain(folder, 3)
    if not 1 <= step <= len(spec["steps"]):
        raise ValueError("Prefix outside the validated range for this chain")
    source = source_path(spec, bird)
    if growth:
        old, logical, current = growth_snapshots(spec, source, step, scratch)
    else:
        old, current = snapshots(spec, source, step, scratch)
        logical = None
    with closing(connect(old)) as pre, closing(connect(current)) as post, \
            (closing(connect(logical)) if logical else nullcontext()) as ref:
        def side(name):
            records, excluded, conflicts = chain_memories(
                state, step, pre, post, ref, split=name, joint_inputs=joint_inputs)
            if joint_inputs and name == "warmup":
                save_conflicts(scratch, conflicts)
            print(f"{name}: {len(records)} retained, exclusions {dict(excluded)}")
            return project(records)
        return spec["chain_id"], old, current, side("warmup"), side("eval"), logical


def prepare(folder, bird, out, step=None, fixed=False, frozen=False, joint_inputs=False,
            transfer=None, snapshot_controls=False):
    if out.exists():
        raise FileExistsError("Choose a fresh output directory")
    spec = read(folder / "spec.json")
    db = spec["db_id"]
    sequence = "steps" in spec
    if sequence != (step is not None):
        raise ValueError("Supply --step for a chain only")
    if frozen and (fixed or step != 3):
        raise ValueError("--frozen requires the three-step holdout with growth")
    if snapshot_controls and (fixed or step != 3 or transfer):
        raise ValueError("Snapshot controls require a three-step growth case")
    if transfer and (frozen or fixed or step != 3):
        raise ValueError("Use --transfer only with a three-step growth case")
    if fixed and not sequence:
        raise ValueError("--fixed applies only to chains")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        scratch = Path(tmp)
        if sequence:
            cid, old, current, history, tests, logical = chain(
                folder, bird, scratch, step, not fixed, joint_inputs)
        else:
            cid, old, current, history, tests = single(folder, bird, scratch, joint_inputs)
        if transfer:
            membership = read(ROOT / "configs/transfer.json")[transfer][cid]
            if set(membership["history"]) != set(history) or not set(membership["tests"]) <= set(tests):
                raise ValueError("Transfer membership differs from the registered subset")
            tests = {q: tests[q] for q in membership["tests"]}
        if not history or not tests or history.keys() & tests.keys():
            raise ValueError("Empty or overlapping splits")
        group = split_group
        if spec.get("transfer"):
            from quality import schema_names, strict_group
            with closing(connect(source_path(spec, bird))) as original_db:
                names = schema_names(original_db)
            def group(sql):
                return strict_group(sql, names)
        def templates(side):
            return {group(r["sql"]) for r in side.values()}
        if templates(history) & templates(tests):
            raise ValueError("A SQL template occurs in both splits")
        snapshot = sha(current)
        ranks = freeze_check(cid, history, tests, snapshot) if frozen else None
        # The engine receives only the original history and the two observations.
        original = {i: r["sql"] for i, r in history.items()}
        bank = write_history(capture(old), original)
        profile, ddl = capture(current), schema_sql(current)
        pool, audit = maintain(bank, profile, ddl)
        dest = scratch / "prepared"
        dest.mkdir()
        if joint_inputs:
            (scratch / "conflicts.json").replace(dest / "conflicts.json")
        write(dest / "case.json", dict(cid=cid, db=db, step=step or 1, growth=sequence and not fixed,
                                       transfer=transfer or spec.get("transfer"),
                                       snapshot=snapshot, frozen=frozen, ranking=ranks))
        write(dest / "history.json", {i: dict(question=r["question"], sql=r["sql"])
                                      for i, r in history.items()})
        write(dest / "questions.json", {i: r["question"] for i, r in tests.items()})
        write(dest / "bank.json", bank)
        write(dest / "rewrites.json", {"remed": pool})
        write(dest / "audit.json", audit)
        write(dest / "oracle.json", {i: r["gold_sql"] for i, r in history.items()})
        write(dest / "references.json", {i: dict(question_id=i, gold=r["gold_sql"], stale_sql=r["sql"])
                                         for i, r in tests.items()})
        if snapshot_controls:
            # Generate once on L0. L3 is used only for replay during scoring.
            initial = dest / "initial"
            initial.mkdir()
            copyfile(old, initial / "current.sqlite")
            copyfile(logical, initial / "growth.sqlite")
            for name in ("history.json", "questions.json", "bank.json"):
                copyfile(dest / name, initial / name)
            write(initial / "case.json", dict(cid=cid, db=db, step=0, growth=False,
                  snapshot=sha(old), replay=sha(logical), frozen=False, ranking=ranks))
            write(initial / "references.json", {
                i: dict(question_id=i, gold=r["sql"], stale_sql=r["sql"]) for i, r in tests.items()})
        # Both builders create the physical snapshot inside this temporary directory.
        if not current.resolve().is_relative_to(scratch.resolve()):
            raise ValueError("Expected a generated snapshot")
        current.replace(dest / "current.sqlite")
        dest.rename(out)
        print(f"{cid}: {len(pool)}/{len(history)} reconstructed, {len(tests)} new questions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("case", "bird", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--step", type=int, help="Chain prefix, e.g. 3")
    p.add_argument("--fixed", action="store_true", help="No arrivals on this chain")
    p.add_argument("--joint-inputs", action="store_true", help="Retain local result rows for Joint")
    p.add_argument("--snapshot-controls", action="store_true", help="Keep initial and growth-only snapshots for replay")
    p.add_argument("--frozen", action="store_true", help="Require exact holdout members and DB hash")
    p.add_argument("--transfer", choices=["B3", "S3"], help="Use the matched transfer membership")
    a = p.parse_args()
    prepare(a.case, a.bird, a.out, a.step, a.fixed, a.frozen, a.joint_inputs, a.transfer,
            a.snapshot_controls)
