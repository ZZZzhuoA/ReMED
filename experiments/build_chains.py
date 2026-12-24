#!/usr/bin/env python3
"""Generate change chains: several migrations applied one after another to one BIRD database.

A chain starts from the original database (v0) and applies up to --length operators in
sequence, each to the previous step's after snapshot, each operator at most once. Renames
(S1, S2) are tried after every other operator, and S2 never renames a table that most
surviving questions read. Reference SQL is migrated step by
step: step k rewrites the step k-1 gold for the step k change, and the result must still
reproduce the v0 answer on v_k, otherwise the question leaves the chain. From step 2 on, *
inside derived tables and subqueries of the current gold is first spelled out against v_{k-1},
so a later step sees every column an earlier rewrite reads. Memories are the v0
SQL, so each step also records whether the v0 SQL is stale on v_k. R1 also edits the before
snapshot and can only open a chain; A1 and S5 (answer change, retired copy) and the controls
are left out. So are questions whose v0 answer may not reproduce: the SQL reads 'now', runs
longer than 10 s on v0, or depends on unspecified row order (reversed scan order, a tie at
the LIMIT boundary, a tie at a bare MIN/MAX, DISTINCT ordered by a column it does not
output); --stability marks them in stability.json for chains generated before this rule, and
usable_chain() then cuts such a chain before its first step left below --min-coverage.
Snapshots are discarded; spec.json replays them deterministically, and
--replay re-migrates the gold of existing chains without choosing new steps.

Chain kinds:
  independent  every step targets a table that no earlier step touched or created
  stacked      every later step targets a table that an earlier step touched or created
"""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import time

import sqlglot
from sqlglot import exp

from build_events import STALE, load_context, materialize, migrate_gold, write_json
from sql_utils import equivalent
from migrations.db import (NotApplicable, columns, connect, copy_database, quote, run, tables,
                           without_rowid)
from migrations.operators import OPERATORS, Context, Question, literal_values
from migrations.rewrite import UnsupportedSQL, base_tables, expand_stars
from repair_sql import columns_by_table, parse

CHAIN_OPS = ("S1", "S2", "S3", "S4", "D1", "D2", "D3", "D4", "D5")
OPENERS = CHAIN_OPS + ("R1",)
# Renames apply almost anywhere, so they are tried only after every other operator.
RENAMES = ("S1", "S2")
# S2 skips a table that more than this share of the surviving questions read.
HUB_SHARE = 0.5
PRODUCT = {"D1": "lookup_table", "S3": "details_table", "D4": "archive_table", "S4": "parent_table"}


# Data growth: in every rowid table with at least GROW_MIN_ROWS rows, GROW_SHARE percent of
# the rows arrive at each of the first GROW_STEPS steps, so v0 holds the rest. Arrival is a
# rowid hash independent of the R1 and A1 hashes; arrived rows keep their rowid. A row never
# arrives before the rows it references through a declared foreign key.
GROW_MIN_ROWS, GROW_SHARE, GROW_STEPS = 200, 4, 5
ARRIVAL = "abs((rowid * 2246822519) % 1000003) % 100"


def foreign_keys(db):
    """(child, parent, [(child column, parent column)]) for declared foreign keys whose
    parent table exists; a missing parent column means the parent's primary key."""
    names = {t.casefold(): t for t in tables(db)}
    found = []
    for child in tables(db):
        keys = {}
        for fk, parent, column, target in db.execute(
                'SELECT id, "table", "from", "to" FROM pragma_foreign_key_list(?)', (child,)):
            keys.setdefault(fk, (names.get(parent.casefold()), []))[1].append((column, target))
        for parent, pairs in keys.values():
            if parent is None:
                continue
            if any(target is None for _, target in pairs):
                pk = [row[0] for row in db.execute(
                    "SELECT name FROM pragma_table_info(?) WHERE pk > 0 ORDER BY pk", (parent,))]
                if len(pk) != len(pairs):
                    continue
                pairs = [(column, target) for (column, _), target in zip(pairs, pk)]
            found.append((child, parent, pairs))
    return found


def arrivals(db):
    """Temp tables holding the arrival step of every row of every rowid table (0: present
    at v0): its own hash step, raised to the earliest arrival among the parent rows each of
    its foreign keys matches, until no step changes."""
    arrival = {}
    for i, table in enumerate(t for t in tables(db) if not without_rowid(db, t)):
        name, arrival[table] = quote(table), f"temp.arrival_{i}"
        own = "0"
        if db.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] >= GROW_MIN_ROWS:
            own = (f"CASE WHEN {ARRIVAL} < {GROW_SHARE * GROW_STEPS} "
                   f"THEN {ARRIVAL} / {GROW_SHARE} + 1 ELSE 0 END")
        db.execute(f"CREATE TEMP TABLE arrival_{i} (rid INTEGER PRIMARY KEY, step INTEGER)")
        db.execute(f"INSERT INTO {arrival[table]} SELECT rowid, {own} FROM {name}")
    links = [(c, p, pairs) for c, p, pairs in foreign_keys(db) if c in arrival and p in arrival]
    changed = True
    while changed:
        changed = False
        for child, parent, pairs in links:
            on = " AND ".join(f"p.{quote(target)} = c.{quote(column)}" for column, target in pairs)
            try:
                changed |= db.execute(
                    f"UPDATE {arrival[child]} AS a SET step = x.step FROM ("
                    f"SELECT c.rowid AS rid, MIN(pa.step) AS step FROM {quote(child)} AS c "
                    f"JOIN {quote(parent)} AS p ON {on} JOIN {arrival[parent]} AS pa "
                    f"ON pa.rid = p.rowid GROUP BY c.rowid) AS x "
                    f"WHERE a.rid = x.rid AND x.step > a.step").rowcount > 0
            except sqlite3.Error:  # a declared key naming a column that does not exist
                continue
    return arrival


def grown(source, k, path):
    """A copy of source as of step k: the rows that arrive after step k are removed. A row of
    a WITHOUT ROWID table has no arrival step of its own; it is removed with the rowid
    parent rows it references when all of them arrive after step k."""
    copy_database(source, path)
    with closing(sqlite3.connect(path)) as db, db:
        arrival = arrivals(db)
        for child, parent, pairs in foreign_keys(db):
            if child in arrival or parent not in arrival:
                continue
            keys = ", ".join(f"c.{quote(column)}" for column, _ in pairs)
            targets = ", ".join(f"p.{quote(target)}" for _, target in pairs)
            try:
                db.execute(f"DELETE FROM {quote(child)} AS c WHERE ({keys}) IN ("
                           f"SELECT {targets} FROM {quote(parent)} AS p JOIN {arrival[parent]} "
                           f"AS pa ON pa.rid = p.rowid GROUP BY {targets} "
                           f"HAVING MIN(pa.step) > {k})")
            except sqlite3.Error:  # a declared key naming a column that does not exist
                continue
        for table, rows in arrival.items():
            db.execute(f"DELETE FROM {quote(table)} WHERE rowid IN "
                       f"(SELECT rid FROM {rows} WHERE step > {k})")
    return path


_growing, _guard = {}, threading.Lock()


def shared_growth(source, k, cache):
    """grown(source, k) built once per process under cache and left read-only, since it
    depends on nothing else and chain operators only write their after snapshot."""
    path = cache / f"{source.stem}.grown{k}.sqlite"
    with _guard:
        lock = _growing.setdefault(path, threading.Lock())
    with lock:
        if not path.exists():
            cache.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".partial")
            partial.unlink(missing_ok=True)
            grown(source, k, partial)
            partial.chmod(0o444)
            partial.rename(path)
    return path


def growth_snapshots(spec, source, k, folder, cache=None):
    """With data growth: the logical database when memories were written (L0) and at step k
    (Lk), both as the first step's before snapshot (which R1 edits), and the physical v_k:
    the chain's first k operators applied to the step k data. With cache, the grown copies
    are shared across chains (shared_growth)."""
    def data(j):
        return (shared_growth(source, j, cache) if cache
                else grown(source, j, folder / f"grown{j}.sqlite"))

    first = spec["steps"][0]
    l0 = data(0)
    if OPERATORS[first["operator"]].changes_before:
        sub = folder / "logical0"
        sub.mkdir()
        l0, _, _ = materialize(OPERATORS[first["operator"]], first["target"], l0, sub)
    current, lk = data(k), None
    for step in spec["steps"][:k]:
        sub = folder / f"step{step['step']}"
        sub.mkdir()
        before, after, _ = materialize(OPERATORS[step["operator"]], step["target"], current, sub)
        lk = lk or before
        current = after
    return l0, lk, current


def dev_databases(db_ids, count=20):
    """The registered development split of BIRD train (database-level split)."""
    return sorted(db_ids, key=lambda d: hashlib.sha256(d.encode()).hexdigest())[:count]


def rank(*parts):
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def footprint(op, target, touched, created):
    """Tables touched so far and tables created so far, under their names after this step,
    and the column this step leaves behind."""
    if op.key == "S2":
        def renamed(names):
            return {target["new_table"] if t == target["table"] else t for t in names}
        return renamed(touched) | {target["new_table"]}, renamed(created), None
    touched = touched | {target["table"]}
    if op.key in PRODUCT:
        touched.add(target[PRODUCT[op.key]].casefold())
        created = created | {target[PRODUCT[op.key]].casefold()}
    column = None
    if op.key == "S1":
        column = (target["table"], target["new_column"].casefold())
    elif op.key == "S4":
        column = (target["parent_table"].casefold(), target["new_column"].casefold())
    elif "column" in target:
        column = (target["table"], target["column"])
    return touched, created, column


# Preferred first in stacked chains.
RELATIONS = ("same_column", "product", "same_table")


def relation(target, touched, created, last_column):
    if target["table"] not in touched:
        return "independent"
    if last_column and (target["table"], target.get("column")) == last_column:
        return "same_column"
    return "product" if target["table"] in created else "same_table"


NOW = re.compile(r"'now'|\bcurrent_(?:date|time|timestamp)\b", re.I)
# A v0 query slower than this risks the 30 s execution timeout on later, larger snapshots.
SLOW_SECONDS = 10


def boundary_tie(db, tree):
    """The outermost ORDER BY ... LIMIT n OFFSET m has equal sort keys on both sides of a
    window edge: rows m and m + 1, or rows m + n and m + n + 1."""
    limit, offset = tree.args.get("limit"), tree.args.get("offset")
    if not (tree.args.get("order") and limit and limit.expression.is_int
            and (offset is None or offset.expression.is_int)):
        return False
    projections = tree.expressions
    aliases = {p.alias.casefold(): p.this for p in projections if isinstance(p, exp.Alias)}
    keys = []
    for ordered in tree.args["order"].expressions:
        key = ordered.this
        if isinstance(key, exp.Literal) and key.is_int:
            key = projections[int(key.this) - 1]
            key = key.this if isinstance(key, exp.Alias) else key
        elif isinstance(key, exp.Column) and not key.table and key.name.casefold() in aliases:
            key = aliases[key.name.casefold()]
        keys.append(key.copy())
    skip = int(offset.expression.this) if offset else 0
    edges = [skip + int(limit.expression.this)] + ([skip] if skip else [])
    probe = tree.copy()
    probe.set("expressions", [p.copy() for p in projections]
              + [exp.alias_(k, f"__key{i}") for i, k in enumerate(keys)])
    probe.set("limit", exp.Limit(expression=exp.Literal.number(2)))
    for edge in edges:
        probe.set("offset", exp.Offset(expression=exp.Literal.number(edge - 1)))
        rows, _, error = run(db, probe.sql(dialect="sqlite"))
        if not error and len(rows) == 2 and rows[0][-len(keys):] == rows[1][-len(keys):]:
            return True
    return False


def distinct_order(tree):
    """SELECT DISTINCT ordered by an expression it does not output: which collapsed row
    supplies the sort key is undefined."""
    if not (tree.args.get("distinct") and tree.args.get("order")):
        return False
    outputs = set()
    for p in tree.expressions:
        outputs |= {p.alias_or_name.casefold(), (p.this if isinstance(p, exp.Alias) else p)
                    .sql(dialect="sqlite").casefold()}
    return any(not (isinstance(k, exp.Literal) or k.sql(dialect="sqlite").casefold() in outputs
                    or (isinstance(k, exp.Column) and k.name.casefold() in outputs))
               for k in (o.this for o in tree.args["order"].expressions))


def extreme_tie(db, tree):
    """Bare columns next to one MIN or MAX without GROUP BY, and several rows reach it."""
    if tree.args.get("group"):
        return False
    extremes = [a for p in tree.expressions for a in p.find_all(exp.Min, exp.Max)]
    if len(extremes) != 1 or extremes[0].expressions:
        return False
    if all(p.find(exp.AggFunc) for p in tree.expressions):
        return False
    inner = tree.copy()
    inner.set("expressions", [extremes[0].copy()])
    probe = tree.copy()
    probe.set("expressions", [exp.Count(this=exp.Star())])
    for query in (inner, probe):
        for arg in ("order", "limit", "offset"):
            query.set(arg, None)
    probe.where(exp.EQ(this=extremes[0].this.copy(), expression=exp.Subquery(this=inner)),
                copy=False)
    rows, _, error = run(db, probe.sql(dialect="sqlite"))
    return not error and rows[0][0] > 1


def instability(db, sql):
    """Why the v0 answer of sql may not reproduce on a later snapshot, or None."""
    if NOW.search(sql):
        return "now"
    start = time.monotonic()
    rows, _, error = run(db, sql)
    if error:
        return f"error: {error}"
    if time.monotonic() - start > SLOW_SECONDS:
        return "slow"
    db.execute("PRAGMA reverse_unordered_selects = ON")
    try:
        flipped, _, error = run(db, sql)
    finally:
        db.execute("PRAGMA reverse_unordered_selects = OFF")
    if error or not equivalent(rows, flipped, sql):
        return "scan order"
    try:
        tree = parse(sql)
    except (UnsupportedSQL, sqlglot.errors.SqlglotError):
        return None
    if isinstance(tree, exp.Select):
        if distinct_order(tree):
            return "distinct order"
        if boundary_tie(db, tree):
            return "tie at limit"
        if extreme_tie(db, tree):
            return "tie at min/max"
    return None


def spelled_out(db, s, ordered):
    """The current gold with * spelled out below the outermost query, so later steps see
    every column it reads; the original when spelling out fails or changes the answer."""
    try:
        sql = expand_stars(s["sql"], ordered)
    except (UnsupportedSQL, sqlglot.errors.SqlglotError):
        return s["sql"]
    if sql == s["sql"]:
        return sql
    rows, _, error = run(db, sql)
    return sql if not error and equivalent(s["reference"], rows, sql) else s["sql"]


def step_context(db_id, path, alive, min_coverage):
    """The surviving questions with their current gold SQL, executed on path."""
    records = []
    with closing(connect(path)) as db:
        schema = columns_by_table(db)
        ordered = {t.casefold(): [c["name"] for c in columns(db, t)] for t in tables(db)}
        for s in alive:
            s["sql"] = spelled_out(db, s, ordered)
            rows, reads, error = run(db, s["sql"])
            try:
                names = base_tables(s["sql"])
            except (UnsupportedSQL, sqlglot.errors.SqlglotError):
                names = set()
            r = s["record"]
            records.append(Question(
                qid=r["question_id"], sql=s["sql"], question=r["question"],
                evidence=r["evidence"], difficulty=r["difficulty"], split=r["split"],
                rows=rows, reads=reads, error=error, tables=names,
                literals=literal_values(s["sql"])))
    return Context(db_id, path, records, schema, min_coverage)


def apply_step(op, target, ctx, state, folder, first):
    """Materialize one step and migrate every surviving question. Returns the after
    snapshot, the catalog note and per-question results."""
    before, after, note = materialize(op, target, ctx.path, folder)
    results = {}
    with closing(connect(after)) as post, closing(connect(before)) as pre:
        for q in ctx.questions:
            s = state[q.qid]
            if q.error:
                results[q.qid] = {"status": "excluded", "reason": "gold fails before the step"}
                continue
            if first:
                rows, _, error = run(pre, q.sql)
                if error:
                    results[q.qid] = {"status": "excluded", "reason": "before snapshot error"}
                    continue
                s["reference"] = rows
            reference = s["reference"]
            if op.touches(q, target):
                form, sql, _, reason = migrate_gold(op, q, target, ctx.schema, post, reference)
                results[q.qid] = ({"status": "excluded", "reason": reason} if reason else
                                  {"status": "touched", "sql": sql, "form": form})
            else:
                rows, _, error = run(post, q.sql)
                ok = not error and equivalent(reference, rows, q.sql)
                results[q.qid] = ({"status": "control", "sql": q.sql} if ok else
                                  {"status": "excluded", "reason": "untouched answer changed"})
        for qid, result in results.items():
            if result["status"] == "excluded":
                continue
            v0 = state[qid]["record"]["before_sql"]
            rows, _, error = run(post, v0)
            result["memory"] = ("execution_error" if error else "same_result"
                                if equivalent(state[qid]["reference"], rows, v0) else "silent_error")
    return after, note, results


def verified(results, questions):
    split = {q.qid: q.split for q in questions}
    return Counter(split[qid] for qid, r in results.items() if r["status"] == "touched")


def new_state(base_ctx):
    return {q.qid: {"record": {"question_id": q.qid, "split": q.split, "question": q.question,
                               "evidence": q.evidence, "difficulty": q.difficulty,
                               "before_sql": q.sql},
                    "sql": q.sql, "steps": []}
            for q in base_ctx.questions if not q.error}


def advance(state, results, k):
    for qid, s in state.items():
        if s.get("dropped"):
            continue
        r = results.get(qid, {"status": "excluded", "reason": "not in context"})
        s["steps"].append(r)
        if r["status"] == "excluded":
            s["dropped"] = k
        else:
            s["sql"] = r["sql"]


def chain_context(db_id, source, base_ctx, state, current, k, min_coverage):
    if k == 1:
        return Context(db_id, source, [q for q in base_ctx.questions if q.qid in state],
                       base_ctx.schema, min_coverage)
    alive = [s for s in state.values() if not s.get("dropped")]
    return step_context(db_id, current, alive, min_coverage)


def replay_chain(spec, source, base_ctx, workdir, min_coverage):
    """Re-migrate the gold of an existing chain: the same operators and targets in order."""
    state = new_state(base_ctx)
    current, current_dir = source, None
    try:
        for step in spec["steps"]:
            k, op = step["step"], OPERATORS[step["operator"]]
            ctx = chain_context(spec["db_id"], source, base_ctx, state, current, k, min_coverage)
            folder = Path(tempfile.mkdtemp(dir=workdir, prefix=f".chain-{k}-"))
            after, _, results = apply_step(op, step["target"], ctx, state, folder, k == 1)
            advance(state, results, k)
            if current_dir is not None:
                shutil.rmtree(current_dir)
            current, current_dir = after, folder
            print(f"    step {k}: {op.key} {step['target']['table']}, "
                  f"alive {sum(not s.get('dropped') for s in state.values())}", file=sys.stderr)
    finally:
        if current_dir is not None:
            shutil.rmtree(current_dir, ignore_errors=True)
    return state


def build_chain(args, db_id, source, base_ctx, kind, seed, used_openers, workdir):
    state = new_state(base_ctx)
    steps, touched, created, last_column = [], set(), set(), None
    current, current_dir = source, None
    try:
        for k in range(1, args.length + 1):
            ctx = chain_context(db_id, source, base_ctx, state, current, k, args.min_coverage)
            used = {s["operator"] for s in steps}
            ops = sorted((key for key in (OPENERS if k == 1 else CHAIN_OPS)
                          if key in args.ops and key not in used),
                         key=lambda key: (key in RENAMES, rank(seed, k, key)))
            splits = Counter(q.split for q in ctx.questions if q.error is None)
            options = []
            with closing(connect(current)) as db:
                for key in ops:
                    op = OPERATORS[key]
                    ctx.min_coverage = op.min_coverage or args.min_coverage
                    found = []
                    for target in op.candidates(ctx, db):
                        rel = ("independent" if k == 1
                               else relation(target, touched, created, last_column))
                        if k > 1 and (rel == "independent") != (kind == "independent"):
                            continue
                        if k == 1 and (key, target["table"]) in used_openers:
                            continue
                        if key == "S2" and any(n > HUB_SHARE * splits[s] for n, s in
                                               zip(target["coverage"], ("warmup", "eval"))):
                            continue
                        found.append((op, target, rel))
                    found.sort(key=lambda o: RELATIONS.index(o[2]) if o[2] in RELATIONS else 0)
                    options += found[:args.per_op_tries]
            if kind == "stacked":
                options.sort(key=lambda o: (o[0].key in RENAMES,
                                            RELATIONS.index(o[2]) if o[2] in RELATIONS else 0))
            chosen = None
            for op, target, rel in options[:args.attempts]:
                folder = Path(tempfile.mkdtemp(dir=workdir, prefix=f".chain-{k}-"))
                try:
                    after, note, results = apply_step(op, target, ctx, state, folder, k == 1)
                except (NotApplicable, sqlite3.Error) as exc:
                    shutil.rmtree(folder)
                    print(f"    step {k} skip {op.key} {target['table']}: {exc}", file=sys.stderr)
                    continue
                cover = verified(results, ctx.questions)
                if min(cover["warmup"], cover["eval"]) >= (op.min_coverage or args.min_coverage):
                    chosen = op, target, rel, after, note, results, folder
                    break
                shutil.rmtree(folder)
            if chosen is None:
                break
            op, target, rel, after, note, results, folder = chosen
            advance(state, results, k)
            steps.append({"step": k, "operator": op.key, **op.spec(), "target": target,
                          "relation": rel, "after_catalog": note})
            touched, created, last_column = footprint(op, target, touched, created)
            if current_dir is not None:
                shutil.rmtree(current_dir)
            current, current_dir = after, folder
            print(f"    step {k}: {op.key} {target['table']} {target.get('column', '')} ({rel}), "
                  f"alive {sum(not s.get('dropped') for s in state.values())}", file=sys.stderr)
    finally:
        if current_dir is not None:
            shutil.rmtree(current_dir, ignore_errors=True)
    return steps, state


def chain_summary(steps, state):
    per_step = []
    for k in range(1, len(steps) + 1):
        c = Counter()
        for s in state.values():
            if len(s["steps"]) < k:
                continue
            r = s["steps"][k - 1]
            split = s["record"]["split"]
            c[f"{r['status']}_{split}"] += 1
            if r["status"] != "excluded":
                c[f"alive_{split}"] += 1
                c[f"memory_{r['memory']}_{split}"] += 1
        per_step.append(dict(c))
    return {"length": len(steps), "steps": [
        {"operator": s["operator"], "table": s["target"]["table"],
         "column": s["target"].get("column"), "relation": s["relation"]} for s in steps],
        "per_step": per_step}


def unstable_ids(folder):
    path = folder / "stability.json"
    return {int(qid) for qid in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else set()


def usable_chain(folder, min_coverage):
    """A chain without the questions its database's stability.json lists, cut before the
    first step left with fewer than min_coverage verified affected questions in a split.
    Returns (spec, state, per-step summary); fewer than 2 steps means the chain is unused."""
    spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
    unstable = unstable_ids(folder.parent.parent)
    state = {x["question_id"]: {"record": x, "steps": x["steps"]}
             for x in json.loads((folder / "questions.json").read_text(encoding="utf-8"))
             if x["question_id"] not in unstable}
    per_step = chain_summary(spec["steps"], state)["per_step"]
    length = next((k for k, s in enumerate(per_step)
                   if min(s.get("touched_warmup", 0), s.get("touched_eval", 0)) < min_coverage),
                  len(per_step))
    spec = {**spec, "steps": spec["steps"][:length]}
    for s in state.values():
        s["steps"] = s["steps"][:length]
    return spec, state, per_step[:length]


def report(out, min_coverage):
    """One line per chain under out: operators (* marks a step on an earlier step's table),
    then stale v0 memories over surviving warmup memories at each step, after usable_chain()."""
    totals, unused = {}, []
    for path in sorted(out.glob("**/chains/*/spec.json")):
        spec, _, per_step = usable_chain(path.parent, min_coverage)
        if len(per_step) < 2:
            unused.append(spec["chain_id"])
            continue
        cells = []
        for k, s in enumerate(per_step, 1):
            alive = s.get("alive_warmup", 0)
            stale = sum(s.get(f"memory_{o}_warmup", 0) for o in STALE)
            cells.append(f"{stale}/{alive}")
            t = totals.setdefault((spec["kind"], k), Counter())
            t["chains"] += 1
            t["stale"] += stale
            t["alive"] += alive
        ops = "-".join(x["operator"] + ("" if x["relation"] == "independent" else "*")
                       for x in spec["steps"])
        print(f"{spec['chain_id']}\t{ops}\t{' '.join(cells)}")
    for (kind, k), t in sorted(totals.items()):
        print(f"{kind} step {k}: {t['chains']} chains, stale {t['stale']}/{t['alive']}")
    print(f"unused after the stability filter: {len(unused)} {' '.join(unused)}")


def stability(out, source):
    """Write out/stability.json: v0 questions of the chains under out whose answer may not
    reproduce, with the reason."""
    questions = {}
    for path in sorted(out.glob("chains/*/questions.json")):
        for x in json.loads(path.read_text(encoding="utf-8")):
            if x["steps"] and x["steps"][0].get("reason") != "gold fails before the step":
                questions[x["question_id"]] = x["before_sql"]
    found = {}
    with closing(connect(source)) as db:
        for qid, sql in sorted(questions.items()):
            reason = instability(db, sql)
            if reason:
                found[str(qid)] = reason
    write_json(out / "stability.json", found)
    print(f"{len(found)}/{len(questions)} unstable: {dict(Counter(found.values()))}",
          file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bird", type=Path, help="BIRD directory with train.json and train_databases")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", action="store_true", help="Summarize the chains under --out")
    parser.add_argument("--dbs", nargs="*", help="Database ids (default: the 20 dev databases)")
    parser.add_argument("--ops", nargs="*", default=list(OPENERS), choices=list(OPENERS))
    parser.add_argument("--kinds", nargs="*", default=["independent", "stacked"],
                        choices=["independent", "stacked"])
    parser.add_argument("--per-kind", type=int, default=4, help="Chains per kind and database")
    parser.add_argument("--length", type=int, default=5)
    parser.add_argument("--min-coverage", type=int, default=3,
                        help="Minimum verified affected questions per split at every step")
    parser.add_argument("--attempts", type=int, default=12, help="Targets tried per step")
    parser.add_argument("--per-op-tries", type=int, default=2,
                        help="Targets per operator considered at each step")
    parser.add_argument("--replay", type=Path,
                        help="Re-migrate the gold of the chains under this directory instead")
    parser.add_argument("--stability", action="store_true",
                        help="Write stability.json for the chains of one database (--dbs) under --out")
    args = parser.parse_args()
    if args.report:
        report(args.out, args.min_coverage)
        return
    if args.bird is None:
        parser.error("--bird is required")
    if args.stability:
        if not args.dbs or len(args.dbs) != 1:
            parser.error("--stability takes exactly one database in --dbs")
        db_id = args.dbs[0]
        stability(args.out, args.bird / "train_databases" / db_id / f"{db_id}.sqlite")
        return

    bird, out = args.bird.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    questions = json.loads((bird / "train.json").read_text(encoding="utf-8-sig"))
    for i, q in enumerate(questions):
        q.setdefault("question_id", i)
    db_ids = args.dbs or dev_databases({q["db_id"] for q in questions})
    index_path = out / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}

    def save(chain_id, db_id, kind, steps, state):
        folder = out / "chains" / chain_id
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "spec.json", {"chain_id": chain_id, "db_id": db_id,
                                          "kind": kind, "steps": steps})
        write_json(folder / "questions.json", [
            {**s["record"], "steps": s["steps"], "dropped_at": s.get("dropped")}
            for s in state.values()])
        index[chain_id] = {"db_id": db_id, "kind": kind, **chain_summary(steps, state)}
        write_json(index_path, index)

    specs = ([json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.replay.glob("chains/*/spec.json"))]
             if args.replay else [])
    for db_id in db_ids:
        source = bird / "train_databases" / db_id / f"{db_id}.sqlite"
        base_ctx = load_context(db_id, source, [q for q in questions if q["db_id"] == db_id],
                                args.min_coverage)
        print(f"[{db_id}] {len(base_ctx.questions)} questions", file=sys.stderr)
        if args.replay:
            for spec in specs:
                if spec["db_id"] != db_id or spec["chain_id"] in index:
                    continue
                print(f"  {spec['chain_id']} (replay)", file=sys.stderr)
                state = replay_chain(spec, source, base_ctx, out, args.min_coverage)
                save(spec["chain_id"], db_id, spec["kind"], spec["steps"], state)
            continue
        with closing(connect(source)) as db:
            for q in base_ctx.questions:
                if q.error is None and (reason := instability(db, q.sql)):
                    q.error = f"unstable: {reason}"
        used_openers = set()
        for kind in args.kinds:
            for n in range(args.per_kind):
                chain_id = f"{db_id}__{kind}__{n}"
                if chain_id in index:
                    used_openers.add((index[chain_id]["steps"][0]["operator"],
                                      index[chain_id]["steps"][0]["table"]))
                    continue
                print(f"  {chain_id}", file=sys.stderr)
                steps, state = build_chain(args, db_id, source, base_ctx, kind,
                                           rank(chain_id), used_openers, out)
                if len(steps) < 2:
                    print(f"  {chain_id}: only {len(steps)} step(s), dropped", file=sys.stderr)
                    continue
                used_openers.add((steps[0]["operator"], steps[0]["target"]["table"]))
                save(chain_id, db_id, kind, steps, state)


if __name__ == "__main__":
    main()
