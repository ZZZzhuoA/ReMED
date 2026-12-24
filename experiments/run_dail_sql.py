#!/usr/bin/env python3
"""Run DAIL-SQL (Gao et al., VLDB 2024) on single-change events.

DAIL-SQL's own schema linking, example selector and prompt templates build the
prompts. Each event's warmup items are the example pool and the post-change
snapshot is the database. Memory arms share one example ranking and differ only
in the SQL shown for each example.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import json
import os
from pathlib import Path
import re
import shutil
import sys

import sqlglot
from sqlglot import exp

from build_events import STALE
from sql_utils import equivalent
from migrations.db import columns, connect, run, tables
from rebuild_event import rebuild
from stale_refs import stale_reference

ARMS = ("none", "stale", "checked", "repaired")
# Abstraction ablation (optional): the stale
# examples, rendered by sqlglot as is, without literal values, and without names too.
MASK_ARMS = ("reformat", "mask_values", "mask_all")
# Black-box repairs (2026-11-28 16:55): the stale examples with the SQL that
# a maintenance method produced, with stale SQL as the fallback.
REWRITE_ARMS = ("single", "joint", "views")
# run_for_bird.sh, first pass.
SETTINGS = {"prompt_repr": "SQL", "example_type": "QA", "selector_type": "EUCDISQUESTIONMASK",
            "k_shot": 7, "max_seq_len": 4096, "max_ans_len": 200, "scope_factor": 100,
            "tokenizer": "gpt-3.5-turbo"}


def question_toks(question):
    """bird_pre_process tokenization from DAIL-SQL data_preprocess.py."""
    tokens = []
    for token in question.split(" "):
        if not token:
            continue
        if token[-1] in "?.:;," and len(token) > 1:
            tokens += [token[:-1], token[-1]]
        else:
            tokens.append(token)
    return tokens


class Lemmatizer:
    """Stands in for DAIL-SQL's GloVe embedder, whose CoreNLP lemmas need Java.
    Schema linking only uses its tokenize methods."""

    def __init__(self):
        from nltk.stem import WordNetLemmatizer
        self.lemma = WordNetLemmatizer().lemmatize

    def tokenize_for_copying(self, text):
        words = [w.lower() for w in re.findall(r"\w+|[^\w\s]", text)]
        return [self.lemma(w) for w in words], words

    def tokenize(self, text):
        return self.tokenize_for_copying(text)[0]


def spider_schema(path, db_id, original):
    """tables.json entry for a snapshot. Unchanged names keep BIRD's natural names."""
    tables_orig = original["table_names_original"]
    natural_tables = {t.casefold(): n for t, n in zip(tables_orig, original["table_names"])}
    natural_columns = {(tables_orig[t].casefold(), c.casefold()): n
                       for (t, c), (_, n) in zip(original["column_names_original"],
                                                 original["column_names"]) if t >= 0}

    def words(name):
        return re.sub(r"([a-z])([A-Z])", r"\1 \2", name).replace("_", " ").lower()

    entry = {"db_id": db_id, "table_names_original": [], "table_names": [],
             "column_names_original": [[-1, "*"]], "column_names": [[-1, "*"]],
             "column_types": ["text"], "primary_keys": [], "foreign_keys": []}
    index, keys_of = {}, {}
    with closing(connect(path)) as db:
        names = tables(db)
        for i, table in enumerate(names):
            entry["table_names_original"].append(table)
            entry["table_names"].append(natural_tables.get(table.casefold(), words(table)))
            keys = keys_of[table.casefold()] = []
            for col in columns(db, table):
                key = (table.casefold(), col["name"].casefold())
                index[key] = len(entry["column_names"])
                if col["pk"]:
                    keys.append(index[key])
                entry["column_names_original"].append([i, col["name"]])
                entry["column_names"].append([i, natural_columns.get(key, words(col["name"]))])
                entry["column_types"].append((col["type"] or "text").lower())
            if keys:
                entry["primary_keys"].append(keys[0] if len(keys) == 1 else keys)
        for table in names:
            rows = db.execute('SELECT "table", "from", "to" FROM pragma_foreign_key_list(?)', (table,))
            for parent, child_col, parent_col in rows:
                child = index.get((table.casefold(), child_col.casefold()))
                if parent_col is None:
                    target = keys_of.get(parent.casefold()) or [None]
                    target = target[0]
                else:
                    target = index.get((parent.casefold(), parent_col.casefold()))
                if child is not None and target is not None:
                    entry["foreign_keys"].append([child, target])
    return entry


def stage(spec, records, after, root, evidence, original):
    """Lay out one event the way DAIL-SQL expects dataset/bird."""
    db_id = spec["db_id"]
    folder = root / "database" / db_id
    folder.mkdir(parents=True, exist_ok=True)
    link = folder / f"{db_id}.sqlite"
    link.unlink(missing_ok=True)
    try:
        link.symlink_to(after.resolve())
    except OSError:
        shutil.copyfile(after, link)
    schema = spider_schema(after, db_id, original)
    (root / "tables.json").write_text(json.dumps([schema], indent=1), encoding="utf-8")

    def item(r, sql):
        text = r["question"]
        if evidence and r["evidence"]:
            text = f"{text} {r['evidence']}".strip()
        return {"question_id": r["question_id"], "db_id": db_id, "question": text,
                "question_toks": question_toks(text), "query": sql}

    usable = [r for r in records if r["status"] != "excluded"]
    train = [item(r, r["before_sql"]) for r in usable if r["split"] == "warmup"]
    test = [item(r, r["after_sql"]) for r in usable if r["split"] == "eval"]
    for name, rows in (("train.json", train), ("dev.json", test)):
        (root / name).write_text(json.dumps(rows, indent=1), encoding="utf-8")


def link_schema(root):
    """schema_linking_producer from data_preprocess.py with the BIRD settings."""
    from utils.datasets.spider import load_tables
    from utils.linking_process import SpiderEncoderV2Preproc

    schemas, _ = load_tables([root / "tables.json"])
    processor = SpiderEncoderV2Preproc(str(root), min_freq=4, max_count=5000,
                                       include_table_name_in_column=False, word_emb=Lemmatizer(),
                                       fix_issue_16_primary_keys=True, compute_sc_link=True,
                                       compute_cv_link=False)
    for name, section in (("dev.json", "test"), ("train.json", "train")):
        for item in json.loads((root / name).read_text(encoding="utf-8")):
            processor.add_item(item, schemas[item["db_id"]], section, None)
    processor.save()


def masked(sql, level, known):
    """An example SQL rendered by sqlglot; level 1 hides values, level 2 also names.
    known holds the database's column names: SQLite reads any other double-quoted
    name as a string."""
    tree = sqlglot.parse_one(sql, read="sqlite")
    if level >= 1:
        for node in list(tree.find_all(exp.Column)):
            if not node.table and node.this.quoted and node.name.casefold() not in known:
                node.replace(exp.Literal.string(node.name))
    names = {"table": {}, "column": {}}

    def placeholder(kind, name):
        return names[kind].setdefault(name.casefold(), f"{kind}_{len(names[kind]) + 1}")

    def compared(node):
        return isinstance(node.parent, (exp.Predicate, exp.In, exp.Between)) or (
            isinstance(node.parent, exp.Neg) and isinstance(node.parent.parent, exp.Predicate))

    if level >= 1:
        for node in list(tree.find_all(exp.Literal)):
            if compared(node):
                node.replace(exp.Literal.string("[VALUE]") if node.is_string else exp.var("[NUM]"))
    if level >= 2:
        tables = {t.name.casefold() for t in tree.find_all(exp.Table)}
        for node in tree.find_all(exp.Table):
            node.set("this", exp.to_identifier(placeholder("table", node.name)))
        for node in tree.find_all(exp.Column):
            if node.name != "*":
                node.set("this", exp.to_identifier(placeholder("column", node.name)))
            if node.table and node.table.casefold() in tables:
                node.set("table", exp.to_identifier(placeholder("table", node.table)))
    return tree.sql(dialect="sqlite")


def build_prompts(work, records, known=None, rewrites=None, *, rankings=None):
    from prompt.prompt_builder import prompt_factory
    import utils.data_builder as builder

    skeleton = builder.sql2skeleton
    # sql_metadata cannot parse CTEs; data_pre_process already keeps non-SELECT
    # queries as their own skeleton, but get_pre_skeleton does not.
    builder.sql2skeleton = lambda sql, schema: (skeleton(sql, schema)
                                                if sql.strip()[:6] == "SELECT" else sql)
    load_data = builder.load_data
    s = SETTINGS
    k = s["k_shot"]
    data = load_data("bird", str(work))
    data.get_databases()
    fewshot = prompt_factory(s["prompt_repr"], k, s["example_type"],
                             s["selector_type"])(data=data, tokenizer=s["tokenizer"])
    zeroshot = prompt_factory(s["prompt_repr"], 0, s["example_type"],
                              s["selector_type"])(data=data, tokenizer=s["tokenizer"])
    limits = dict(max_seq_len=s["max_seq_len"], max_ans_len=s["max_ans_len"],
                  scope_factor=s["scope_factor"], cross_domain=False)
    by_id = {r["question_id"]: r for r in records}
    rank = fewshot.get_examples
    questions = []
    for target in data.get_test_json():
        if rankings is None:
            ranked = rank(target, len(fewshot.train_json))
        else:
            items = {str(e["question_id"]): e for e in fewshot.train_json}
            ranked = [items[i] for i in rankings[str(target["question_id"])]]
        chosen = {"stale": ranked[:k], "repaired": ranked[:k],
                  "checked": [e for e in ranked
                              if by_id[e["question_id"]]["existence_check"] is None][:k]}
        prompts = {"none": zeroshot.format(target, **limits)["prompt"]}
        for arm, picks in chosen.items():
            field = "after_sql" if arm == "repaired" else "before_sql"
            examples = [dict(e, query=by_id[e["question_id"]][field]) for e in picks]
            fewshot.get_examples = lambda *_, examples=examples, **__: examples
            prompts[arm] = fewshot.format(target, **limits)["prompt"]
        for level, arm in enumerate(MASK_ARMS if known is not None else ()):
            examples = [dict(e, query=masked(by_id[e["question_id"]]["before_sql"], level, known))
                        for e in chosen["stale"]]
            fewshot.get_examples = lambda *_, examples=examples, **__: examples
            prompts[arm] = fewshot.format(target, **limits)["prompt"]
        for arm, sqls in (rewrites or {}).items():
            examples = [dict(e, query=sqls.get(str(e["question_id"]),
                                               by_id[e["question_id"]]["before_sql"]))
                        for e in chosen["stale"]]
            fewshot.get_examples = lambda *_, examples=examples, **__: examples
            prompts[arm] = fewshot.format(target, **limits)["prompt"]
        fewshot.get_examples = rank
        r = by_id[target["question_id"]]
        shown = [e["question_id"] for e in chosen["stale"]]
        questions.append({
            "question_id": r["question_id"], "status": r["status"], "outcome": r.get("outcome"),
            "gold": r["after_sql"], "stale_sql": r["before_sql"],
            "examples": {arm: [e["question_id"] for e in picks] for arm, picks in chosen.items()},
            "stale_examples": [q for q in shown if by_id[q].get("outcome") in STALE],
            "prompts": prompts,
        })
    return questions


def prepare(args):
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    sys.path.insert(0, str(args.dail.resolve()))
    originals = {t["db_id"]: t for path in args.bird.glob("*_tables.json")
                 for t in json.loads(path.read_text(encoding="utf-8"))}
    for event_id in args.event_ids:
        folder = args.events / "events" / event_id
        spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
        records = json.loads((folder / "questions.json").read_text(encoding="utf-8"))
        dest = args.out / event_id
        _, after = rebuild(spec, args.bird, dest / "snapshot")
        work = dest / "dail"
        root = work / "bird"
        root.mkdir(parents=True, exist_ok=True)
        stage(spec, records, after, root, args.evidence, originals[spec["db_id"]])
        link_schema(root)
        known = None
        if args.mask_arms:
            with closing(connect(after)) as db:
                known = {c["name"].casefold() for t in tables(db) for c in columns(db, t)}
        rewrites = None
        if args.rewrites:
            rewrites = json.loads((args.rewrites / event_id / "rewrites.json")
                                  .read_text(encoding="utf-8"))
        questions = build_prompts(work, records, known, rewrites)
        info = {"event_id": event_id, "system": "DAIL-SQL", "settings": SETTINGS, "spec": spec,
                "evidence": args.evidence, "after": str(after.resolve()), "questions": questions}
        (dest / "prompts.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
        exposed = sum(bool(q["stale_examples"]) for q in questions)
        print(f"{event_id}: {len(questions)} eval questions, {exposed} shown stale examples",
              flush=True)


def postprocess(raw):
    """ask_llm.py cleanup. Chat models often explain before a fenced query instead of
    continuing the trailing SELECT, and may return a complete CTE."""
    raw = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.I)
    fences = re.findall(r"```(?:sql|sqlite)?[ \t]*\n?([\s\S]*?)(?:```|$)", raw, re.I)
    sql = fences[-1] if fences else raw
    sql = " ".join(sql.replace("\n", " ").split()).rstrip(";")
    sql = sql.strip().split("/*")[0]
    if re.match(r"(SELECT|WITH)\b", sql, re.I):
        return sql
    return ("SELECT" if sql.startswith(" ") else "SELECT ") + sql


def reference_answers(db, question):
    """Gold and old-SQL results on the post-change snapshot, or the gold's error message."""
    gold, _, error = run(db, question["gold"])
    if error:
        return error
    stale, _, stale_error = run(db, question["stale_sql"])
    return gold, None if stale_error else stale


def grade(db, question, sql, answers=None):
    answers = reference_answers(db, question) if answers is None else answers
    if isinstance(answers, str):
        raise RuntimeError(f"Gold SQL fails for {question['question_id']}: {answers}")
    gold, stale = answers
    rows, _, error = run(db, sql)
    if error:
        return {"label": "execution_error", "error": error, "copied_stale": False}
    if equivalent(gold, rows, question["gold"]):
        return {"label": "correct", "error": None, "copied_stale": False}
    copied = (stale is not None and not equivalent(stale, gold, question["gold"])
              and equivalent(stale, rows, question["stale_sql"]))
    return {"label": "silent_error", "error": None, "copied_stale": copied}


def selected(questions, scope):
    if scope == "exposed":
        return [q for q in questions if q["stale_examples"]]
    if scope == "touched":
        return [q for q in questions if q["status"] == "touched"]
    if scope == "harm":
        return [q for q in questions if q["status"] == "touched" and q["stale_examples"]
                and q["outcome"] in STALE]
    return questions


def load_records(path):
    """Saved rows by (question, arm, sample). A line cut short by a killed process is
    dropped, so its request runs again."""
    rows = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                print(f"{path}: skipped an incomplete line", flush=True)
                continue
            rows[row["question_id"], row["arm"], row["sample"]] = row
    return rows


def run_event(args, token, folder):
    from runtime import request_completion

    info = json.loads((folder / "prompts.json").read_text(encoding="utf-8"))
    event_id = info["event_id"]
    path = folder / f"records_{args.tag}.jsonl"
    rows = load_records(path)
    if path.is_file() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with open(path, "a", encoding="utf-8") as out:
            out.write("\n")
    questions = selected(info["questions"], args.scope)[:args.limit]

    def reused(q, arm):
        return (arm != "stale" and "stale" in args.arms
                and q["prompts"][arm] == q["prompts"]["stale"])

    pending = [(q, arm, n) for q in questions for arm in args.arms for n in range(args.samples)
               if (q["question_id"], arm, n) not in rows]
    tasks = [t for t in pending if not reused(t[0], t[1])]
    copies = [t for t in pending if reused(t[0], t[1])]
    print(f"{event_id}: {len(tasks)} requests, {len(copies)} reused", flush=True)

    def ask(task):
        q, arm, _ = task
        messages = [{"role": "user", "content": q["prompts"][arm]}]
        try:
            return request_completion(args, token, messages, args.max_tokens)
        except Exception as exc:  # noqa: BLE001 - left pending for the next run
            return exc

    after = Path(info["after"])
    if not after.is_file():
        after = folder / "snapshot" / after.name
    failed = 0
    with closing(connect(after)) as db, \
            open(path, "a", encoding="utf-8", errors="backslashreplace") as out:
        answers = {}
        for q in {q["question_id"]: q for q, _, _ in tasks}.values():
            answers[q["question_id"]] = reference_answers(db, q)
            if isinstance(answers[q["question_id"]], str):
                print(f"{event_id}: gold fails for {q['question_id']}, skipped: "
                      f"{answers[q['question_id']]}", flush=True)
        tasks = [t for t in tasks if not isinstance(answers[t[0]["question_id"]], str)]
        with ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(ask, task): task for task in tasks}
            for future in as_completed(futures):
                (q, arm, n), result = futures[future], future.result()
                try:
                    if isinstance(result, Exception):
                        raise result
                    raw, _, finish = result
                    sql = postprocess(raw)
                    row = {"question_id": q["question_id"], "arm": arm, "sample": n,
                           "status": q["status"], "outcome": q["outcome"],
                           "exposed": bool(q["stale_examples"]), "raw": raw, "sql": sql,
                           "finish": finish, **grade(db, q, sql, answers[q["question_id"]])}
                except Exception as exc:  # noqa: BLE001 - left pending for the next run
                    failed += 1
                    print(f"{event_id}: {q['question_id']}/{arm} failed, left for the next run: "
                          f"{type(exc).__name__}: {str(exc)[:200]}", flush=True)
                    continue
                try:
                    row["stale_ref"] = stale_reference(info["spec"], sql)
                except Exception as exc:  # noqa: BLE001 - recorded as undecidable
                    row["stale_ref"] = None
                    row["stale_ref_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
                rows[q["question_id"], arm, n] = row
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
        for q, arm, n in copies:
            source = rows.get((q["question_id"], "stale", n))
            if source is None:
                continue
            row = {**source, "arm": arm, "reused_from": "stale"}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()
    if failed:
        print(f"{event_id}: {failed} requests failed; run again to fill them in", flush=True)


def summarize(folders, tag):
    rows = []
    for folder in folders:
        rows += load_records(folder / f"records_{tag}.jsonl").values()
    table = {}
    groups = {"all": lambda r: True,
              "touched": lambda r: r["status"] == "touched",
              "exposed": lambda r: r["exposed"],
              "harm": lambda r: r["status"] == "touched" and r["exposed"] and r["outcome"] in STALE}
    for group, keep in groups.items():
        subset = [r for r in rows if keep(r)]
        for arm in ARMS + MASK_ARMS + REWRITE_ARMS:
            hits = [r for r in subset if r["arm"] == arm]
            if hits:
                counts = Counter(r["label"] for r in hits)
                table.setdefault(group, {})[arm] = {
                    "n": len(hits), **counts,
                    "accuracy": round(counts["correct"] / len(hits), 4),
                    "copied_stale": sum(r["copied_stale"] for r in hits),
                    "stale_ref": sum(r.get("stale_ref") is True for r in hits)}
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Build DAIL-SQL prompts for each memory arm")
    p.add_argument("--bird", type=Path, required=True, help="BIRD dev folder with dev_databases/")
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dail", type=Path, default=Path("../third_party/DAIL-SQL"))
    p.add_argument("--evidence", action="store_true", help="Append BIRD evidence as DAIL-SQL does")
    p.add_argument("--mask-arms", action="store_true", help="Also build the MASK_ARMS prompts")
    p.add_argument("--rewrites", type=Path,
                   help="view_memory_pilot.py export output; adds the REWRITE_ARMS prompts")
    p.add_argument("event_ids", nargs="+")
    r = sub.add_parser("run", help="Query the model and grade on the post-change snapshot")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--arms", nargs="+", choices=ARMS + MASK_ARMS + REWRITE_ARMS,
                   default=list(ARMS))
    r.add_argument("--scope", choices=("all", "touched", "exposed", "harm"), default="all")
    r.add_argument("--limit", type=int)
    r.add_argument("--samples", type=int, default=1)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--tag", default="qwen")
    r.add_argument("--env-file", type=Path, default=Path(".env"))
    r.add_argument("--base-url")
    r.add_argument("--model")
    r.add_argument("--max-tokens", type=int, default=1024,
                   help="DAIL-SQL used 200 for models that continue the trailing SELECT")
    r.add_argument("--request-timeout", type=float, default=120)
    r.add_argument("--retries", type=int, default=8,
                   help="Attempts per request; a request that still fails is retried next run")
    r.add_argument("event_ids", nargs="*")
    args = parser.parse_args()

    if args.command == "prepare":
        prepare(args)
        return
    from runtime import load_env
    if args.env_file.is_file():
        load_env(args.env_file)
    args.base_url = args.base_url or os.getenv("LLM_BASE_URL")
    args.model = args.model or os.getenv("LLM_MODEL")
    token = os.getenv("LLM_API_KEY")
    if not all((token, args.model, args.base_url)):
        parser.error("Set LLM_API_KEY, LLM_MODEL, and LLM_BASE_URL in .env or the environment")
    from runtime import thinking_off
    args.disable_thinking = thinking_off(args.model)
    folders = ([args.out / e for e in args.event_ids] if args.event_ids
               else sorted(p.parent for p in args.out.glob("*/prompts.json")))
    for folder in folders:
        run_event(args, token, folder)
    table = summarize(folders, args.tag)
    (args.out / f"summary_{args.tag}.json").write_text(json.dumps(table, indent=2) + "\n",
                                                       encoding="utf-8")
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
