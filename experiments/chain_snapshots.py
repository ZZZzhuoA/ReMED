"""Materialize a fixed-data prefix or validate membership under row arrivals."""
from collections import Counter

from build_chains import instability
from build_events import materialize
from sql_utils import equivalent
from migrations.db import run
from migrations.operators import OPERATORS


def snapshots(spec, source, k, folder):
    """v0 (the step 1 before snapshot, which R1 edits) and v_k, replayed from spec."""
    current, v0 = source, None
    for step in spec["steps"][:k]:
        sub = folder / f"step{step['step']}"
        sub.mkdir()
        before, after, _ = materialize(OPERATORS[step["operator"]], step["target"], current, sub)
        v0 = v0 or before
        current = after
    return v0, current


def definitions(db):
    return {name.casefold(): " ".join((sql or "").split()) for name, sql in db.execute(
        "SELECT name, sql FROM sqlite_schema WHERE type IN ('table', 'view')")}


def chain_memories(state, k, pre, post, logical=None, *, split="warmup"):
    """Questions on the requested side alive at step k, as memories written on v0 and replayed on v_k.
    With data growth (logical is L_k), the migrated gold must still match the v0 SQL on L_k,
    and the v0 SQL must be stable on L0 and L_k; other questions are counted in `excluded`."""
    memories, excluded = [], Counter()
    old, new = definitions(pre), definitions(post)
    for s in state.values():
        x, steps = s["record"], s["steps"]
        if x["split"] != split or len(steps) < k or steps[k - 1]["status"] == "excluded":
            continue
        sql, gold_sql = x["before_sql"], steps[k - 1]["sql"]
        recorded, reads, error = run(pre, sql)
        gold, _, gold_error = run(post, gold_sql)
        if error or gold_error:
            excluded["gold fails"] += 1
            continue
        if logical is not None:
            reference, _, error = run(logical, sql)
            if error or not equivalent(reference, gold, gold_sql):
                excluded["gold diverges under growth"] += 1
                continue
            if instability(pre, sql) or instability(logical, sql):
                excluded["unstable under growth"] += 1
                continue
        now, _, now_error = run(post, sql)
        read = sorted({table for table, _ in reads if table in old})
        memories.append({
            "question_id": x["question_id"], "question": x["question"],
            "sql": sql, "gold_sql": gold_sql, "gold": gold, "outcome": steps[k - 1]["memory"],
            "stale": bool(now_error) or not equivalent(gold, now, gold_sql),
            "touched": any(r["status"] == "touched" for r in steps[:k]),
            "schema_changed": any(old[t] != new.get(t) for t in read),
            "recorded": recorded, "now": now, "now_error": now_error,
            "conflict": bool(now_error) or not equivalent(recorded, now, sql)})
    return memories, excluded
