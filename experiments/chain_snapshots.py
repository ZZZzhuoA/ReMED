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


def chain_memories(state, k, pre, post, logical, *, split, joint_inputs=False):
    """Validate a split at step k. Only Joint uses the original SQL on the new snapshot."""
    memories, excluded, conflicts = [], Counter(), []
    for s in state.values():
        x, steps = s["record"], s["steps"]
        if x["split"] != split or len(steps) < k or steps[k - 1]["status"] == "excluded":
            continue
        sql, gold_sql = x["before_sql"], steps[k - 1]["sql"]
        # Both reference executions determine membership, even without Joint.
        recorded, _, error = run(pre, sql)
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
        item = {"question_id": x["question_id"], "question": x["question"], "sql": sql}
        memories.append({**item, "gold_sql": gold_sql})
        if joint_inputs and split == "warmup":
            now, _, now_error = run(post, sql)
            if now_error or not equivalent(recorded, now, sql):
                conflicts.append({**item, "recorded": recorded, "now": now, "now_error": now_error})
    return memories, excluded, conflicts
