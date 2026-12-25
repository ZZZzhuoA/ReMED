#!/usr/bin/env python3
"""Run OpenSearch-SQL (Xie et al., SIGMOD 2025) on single-change events.

OpenSearch-SQL rewrites DAIL-SQL example selections into Query-CoT-SQL few-shot,
so this reuses the frozen selections in each event's DAIL-SQL prompts.json. The
example rewrites come from OpenSearch-SQL's own parse prompt, applied to the SQL
each memory arm shows. Every arm gets its own data root, and the unchanged
pipeline runs in a child process with only the model client replaced.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from datetime import datetime
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types

from migrations.db import connect
from migrations.operators import FLAG, LOADED
from run_dail_sql import ARMS, grade, selected, spider_schema
from stale_refs import stale_reference

NODES = ("generate_db_schema+extract_col_value+extract_query_noun+column_retrieve_and_other_info"
         "+candidate_generate+align_correct+vote+evaluation")
PARSE_STEP = "prepare_train_queries"
HEADER = ("original_column_name", "column_name", "column_description", "data_format",
          "value_description")
SYSTEM = "You are an SQL expert, skilled in handling various SQL-related issues."


def pipeline_setup(model, bge):
    """run/run_main.sh, with the paper's bge-large-en-v1.5."""
    return {
        "generate_db_schema": {"engine": model, "bert_model": bge, "device": "cpu"},
        "extract_col_value": {"engine": model, "temperature": 0.0},
        "extract_query_noun": {"engine": model, "temperature": 0.0},
        "column_retrieve_and_other_info": {"engine": model, "bert_model": bge, "device": "cpu",
                                           "temperature": 0.3, "top_k": 10},
        "candidate_generate": {"engine": model, "temperature": 0.7, "n": 21,
                               "return_question": "True", "single": "False"},
        "align_correct": {"engine": model, "n": 21, "bert_model": bge, "device": "cpu",
                          "align_methods": "style_align+function_align+agent_align"},
    }


def client_class(base):
    """OpenAI-style client for OpenSearch-SQL. DeepSeek accepts only n=1, so n
    samples become n requests."""
    from runtime import request_completion, thinking_off

    class Client(base):
        def get_ans(self, messages, temperature=0.0, top_p=None, n=1, single=True,
                    debug=False, **_):
            settings = types.SimpleNamespace(
                model=os.environ["LLM_MODEL"], base_url=os.environ["LLM_BASE_URL"],
                temperature=temperature,
                request_timeout=float(os.environ.get("OPENSEARCH_REQUEST_TIMEOUT", 180)),
                disable_thinking=thinking_off(os.environ["LLM_MODEL"]))
            chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": messages}]
            max_tokens = int(os.environ.get("OPENSEARCH_MAX_TOKENS", 800))

            def ask(_):
                content, _, finish = request_completion(settings, os.environ["LLM_API_KEY"],
                                                        chat, max_tokens)
                if finish == "length":
                    print(f"truncated reply in {self.step}", flush=True)
                return content

            with ThreadPoolExecutor(min(n, 8)) as pool:
                replies = list(pool.map(ask, range(n)))
            answer = replies[0] if n == 1 and single else [{"message": {"content": r}}
                                                             for r in replies]
            if self.step != PARSE_STEP:
                self.log_record(messages, answer)
            return answer

    return Client


def load_opensearch(src):
    sys.path.insert(0, str(src.resolve()))
    import llm.model
    Client = client_class(llm.model.req)
    llm.model.model_chose = lambda step, model=None: Client(step, model)
    return Client


def parse_examples(Client, items):
    """prepare_train_queries.py for each (question, SQL) pair."""
    client = Client(PARSE_STEP, os.environ["LLM_MODEL"])
    from database_process.prepare_train_queries import extract_ans

    def one(item):
        question, sql = item
        for _ in range(3):
            try:
                content = client.fewshot_parse(question, "", sql)
                return {"parse": content.strip() + "\n#SQL: " + sql,
                        "extract": extract_ans(sql, content)}
            except Exception as error:  # noqa: BLE001 - the original retries any failure
                last = error
        # The original leaves the row empty and later prints "nan" in its place.
        print(f"Few-shot parse failed, showing the SQL alone for {question!r}: {last}",
              flush=True)
        values = ", ".join(f'"{v}"' for v in re.findall("'((?:''|[^'])*)'", sql) if v != "%Y")
        return {"parse": "#SQL: " + sql, "extract": f"#values: {values}"}

    with ThreadPoolExecutor(8) as pool:
        return dict(zip(items, pool.map(one, items)))


def fewshot(entries):
    """generate_question.py layout for one target question."""
    question_head = "/* Answer the following: "
    sql, ext = "", ""
    for n, (question, parsed) in enumerate(entries, start=1):
        sql += f"\n{question_head}{question} */\n{parsed['parse']}\n"
        if n <= 6:
            ext += f"\n{question_head}{question} */\n{parsed['extract']}\n"
    return ("/* Some SQL examples are provided based on similar problems: */" + sql[:-1],
            "/* Some extract examples are provided based on similar problems: */" + ext[:-1])


def descriptions(source, dest, spec):
    """BIRD column descriptions, carried along with the tables and columns an event
    adds or moves so the post-change schema is documented as fully as the original.
    Descriptions of unchanged columns stay as BIRD wrote them."""
    if dest.is_symlink():
        dest.unlink()
    dest.mkdir(exist_ok=True)
    files = {f.stem.casefold(): f for f in source.glob("*.csv")}
    for f in files.values():
        if not (dest / f.name).exists():
            (dest / f.name).symlink_to(f.resolve())
    target, op = spec["target"], spec["operator"]
    table = target["table_name"]

    def rows(name):
        """CSV rows; latin-1 round-trips any bytes, whatever BIRD's file encoding."""
        path = files.get(name.casefold())
        if path is None:
            return [list(HEADER)]
        return list(csv.reader(io.StringIO(path.read_bytes().decode("latin-1"))))

    def write(name, content):
        path = files.get(name.casefold())
        out = dest / (path.name if path else f"{name}.csv")
        if out.is_symlink() or out.exists():
            out.unlink()
        buffer = io.StringIO()
        csv.writer(buffer, lineterminator="\n").writerows(content)
        out.write_bytes(buffer.getvalue().encode("latin-1"))

    def split(name, columns):
        """(header and rows for columns, header and the remaining rows)."""
        head, *body = rows(name)
        wanted = {c.casefold() for c in columns}
        picked = [r for r in body if r and r[0].strip().casefold() in wanted]
        return [head, *picked], [head, *[r for r in body if r not in picked]]

    def column(name, description, kind, values=""):
        return [name, "", description, kind, values]

    if op in ("S2", "A1", "D4", "N3"):
        new = {"S2": "new_table", "A1": "new_table", "D4": "archive_table",
               "N3": "base_table"}[op]
        write(target[new], rows(table))
    elif op == "S1":
        old = target["column_name"].casefold()
        write(table, [[target["new_column"], *r[1:]] if r and r[0].strip().casefold() == old
                      else r for r in rows(table)])
    elif op == "D1":
        write(target["lookup_table"], [list(HEADER), column(
            "code", f"code stored in {table}.{target['column_name']}", "text"),
            column("label", "original value that the code stands for", "text")])
    elif op == "R1":
        write(table, rows(table) + [column(FLAG, "soft-delete flag", "integer",
                                           "1 marks a deleted row")])
    elif op == "N2":
        write(table, rows(table) + [column(LOADED, "date the row was loaded", "date")])
    elif op == "S3":
        moved, kept = split(table, target["moved"])
        key, _ = split(table, [target["key"]])
        write(target["details_table"], [moved[0], *key[1:], *moved[1:]])
        write(table, kept)
    elif op == "S4":
        moved, kept = split(table, [target["column_name"]])
        renamed = [[target["new_column"], *r[1:]] for r in moved[1:]]
        write(target["parent_table"], rows(target["parent_table"]) + renamed)
        write(table, kept)
    elif op == "S5":
        merged, _ = split(table, list(target["merged"]))
        renamed = [[target["merged"][next(c for c in target["merged"]
                                          if c.casefold() == r[0].strip().casefold())], *r[1:]]
                   for r in merged[1:]]
        write(target["child_table"], rows(target["child_table"]) + renamed)


class ValueEncoder:
    """make_emb.py embeds every distinct string in the database, and events on one
    database share nearly all of them, so each string is encoded once per process."""

    def __init__(self, model):
        self.model, self.seen = model, {}

    def encode(self, texts, **_):
        import numpy as np
        new = [t for t in dict.fromkeys(texts) if t not in self.seen]
        if new:
            self.seen.update(zip(new, self.model.encode(new, show_progress_bar=False)))
        return np.stack([self.seen[t] for t in texts])


def after_snapshot(info, dail_runs, event_id):
    after = Path(info["after"])
    return after if after.is_file() else dail_runs / event_id / "snapshot" / after.name


def in_scope(args, event_id, questions):
    """`controls` is the untouched sample fixed per event when the events were frozen."""
    if args.scope != "controls":
        return selected(questions, args.scope)[:args.limit]
    frozen = json.loads((args.events / "frozen_events.json").read_text(encoding="utf-8"))
    by_id = {q["question_id"]: q for q in questions}
    return [by_id[i] for i in frozen["events"][event_id]["opensearch_controls"]][:args.limit]


def prepare(args):
    Client = load_opensearch(args.opensearch / "src")
    from database_process.make_emb import make_emb, save_emb
    from llm.db_conclusion import db_agent_string
    from sentence_transformers import SentenceTransformer

    bge = SentenceTransformer(args.bge, device="cpu")
    values_bge = ValueEncoder(bge)
    for event_id in args.event_ids:
        info = json.loads((args.dail_runs / event_id / "prompts.json").read_text(encoding="utf-8"))
        folder = args.events / "events" / event_id
        records = json.loads((folder / "questions.json").read_text(encoding="utf-8"))
        db_id = json.loads((folder / "spec.json").read_text(encoding="utf-8"))["db_id"]
        by_id = {r["question_id"]: r for r in records}
        questions = in_scope(args, event_id, info["questions"])
        if not questions:
            print(f"{event_id}: no questions in scope", flush=True)
            continue
        after = after_snapshot(info, args.dail_runs, event_id)
        base = args.out / event_id
        shared = base / "shared"
        db_dir = shared / "dev" / "dev_databases" / db_id
        db_dir.mkdir(parents=True, exist_ok=True)
        link = db_dir / f"{db_id}.sqlite"
        if not link.exists():
            link.symlink_to(after.resolve())
        descriptions(args.bird / "dev_databases" / db_id / "database_description",
                     db_dir / "database_description", info["spec"])
        schema = [spider_schema(after, db_id, next(
            t for t in json.loads((args.bird / "dev_tables.json").read_text(encoding="utf-8"))
            if t["db_id"] == db_id))]
        (shared / "data_preprocess").mkdir(exist_ok=True)
        (shared / "data_preprocess" / "tables.json").write_text(json.dumps(schema, indent=1))

        emb = shared / "emb"
        if not (emb / f"{db_id}_value.pkl.gz").is_file():
            emb.mkdir(exist_ok=True)
            vectors, values = {}, {}
            make_emb(db_id, str(db_dir.parent), vectors, values, values_bge)
            save_emb(vectors, db_id, str(emb))
            save_emb(values, db_id + "_value", str(emb))
        schema_cache = shared / "db_schema.json"
        if not schema_cache.is_file():
            agent = db_agent_string(Client("generate_db_schema", os.environ["LLM_MODEL"]))
            agent.chat_model.step = PARSE_STEP
            all_info, db_col = agent.get_allinfo(None, db_id, str(db_dir / f"{db_id}.sqlite"),
                                                 str(db_dir), str(shared / "data_preprocess"
                                                                  / "tables.json"), bge)
            schema_cache.write_text(json.dumps({db_id: [all_info, db_col]}, indent=1,
                                               ensure_ascii=False))

        cache_path = shared / "parses.json"
        cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
        needed = set()
        for q in questions:
            for arm in (a for a in args.arms if a != "none"):
                field = "after_sql" if arm == "repaired" else "before_sql"
                for m in q["examples"][arm]:
                    needed.add((by_id[m]["question"], by_id[m][field]))
        missing = [item for item in sorted(needed) if json.dumps(item) not in cache]
        for item, parsed in parse_examples(Client, missing).items():
            cache[json.dumps(item)] = parsed
        cache_path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))

        dev = [{"question_id": i, "db_id": db_id, "question": by_id[q["question_id"]]["question"],
                "evidence": "", "SQL": q["gold"],
                "difficulty": by_id[q["question_id"]]["difficulty"]}
               for i, q in enumerate(questions)]
        for arm in args.arms:
            root = base / arm
            (root / "data_preprocess").mkdir(parents=True, exist_ok=True)
            (root / "fewshot").mkdir(exist_ok=True)
            for name in ("dev", "emb"):
                if not (root / name).exists():
                    (root / name).symlink_to((shared / name).resolve())
            shutil.copy(shared / "data_preprocess" / "tables.json", root / "data_preprocess")
            shutil.copy(schema_cache, root / "db_schema.json")
            shutil.copy(args.opensearch / "Bird" / "correct_fewshot2.json", root)
            (root / "data_preprocess" / "dev.json").write_text(json.dumps(dev, indent=1))
            prompts, extracts = [], []
            for q in questions:
                field = "after_sql" if arm == "repaired" else "before_sql"
                ids = [] if arm == "none" else q["examples"][arm]
                entries = [(by_id[m]["question"],
                            cache[json.dumps((by_id[m]["question"], by_id[m][field]))])
                           for m in ids]
                sql_prompt, ext_prompt = fewshot(entries)
                prompts.append({"prompt": sql_prompt})
                extracts.append({"prompt": ext_prompt})
            (root / "fewshot" / "questions.json").write_text(
                json.dumps({"questions": prompts, "extract": extracts}, indent=1,
                           ensure_ascii=False))
        (base / "questions.json").write_text(json.dumps(questions, indent=1, ensure_ascii=False))
        print(f"{event_id}: {len(questions)} questions, {len(missing)} new example parses",
              flush=True)


def finished(result_dir):
    """Question histories in an earlier run that reached the last pipeline node."""
    done = {}
    for f in result_dir.glob("[0-9]*_*.json"):
        try:
            steps = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if any(step.get("node_type") == "evaluation" for step in steps):
            done[f.name] = f
    return done


def drive(args):
    """Child process: one data root through the original RunManager. Questions
    finished by an interrupted earlier run are carried over, not rerun."""
    load_opensearch(args.opensearch / "src")
    from runner.run_manager import RunManager

    os.chdir(args.root)
    dataset = json.loads(Path("data_preprocess/dev.json").read_text(encoding="utf-8"))
    dataset = [{"question_id": i, **q} for i, q in enumerate(dataset)]
    run = argparse.Namespace(
        data_mode="dev", db_root_path=str(args.root), pipeline_nodes=NODES,
        pipeline_setup=json.dumps(pipeline_setup(os.environ["LLM_MODEL"], args.bge)),
        use_checkpoint=False, checkpoint_nodes=None, checkpoint_dir=None, log_level="warning",
        start=0, end=len(dataset), run_start_time=datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
    runs = Path(RunManager.RESULT_ROOT_PATH) / run.data_mode / NODES / Path(run.db_root_path).stem
    earlier = sorted(runs.iterdir()) if runs.is_dir() else []
    done = {}
    for result_dir in earlier:
        done.update(finished(result_dir))
    manager = RunManager(run)
    for name, f in done.items():
        os.link(f, Path(manager.result_directory) / name)
    todo = [q for q in dataset if f"{q['question_id']}_{q['db_id']}.json" not in done]
    print(f"carried over {len(done)} finished questions, {len(todo)} to run", flush=True)
    manager.initialize_tasks(0, len(todo), todo)
    manager.run_tasks()
    manager.generate_sql_files()
    Path("result_dir.txt").write_text(manager.result_directory)
    for result_dir in earlier:
        shutil.rmtree(result_dir)


def run(args):
    jobs = [(event_id, arm) for event_id in args.event_ids for arm in args.arms
            if not (args.out / event_id / arm / "result_dir.txt").is_file()]

    def child(job):
        event_id, arm = job
        root = (args.out / event_id / arm).resolve()
        log = open(root / "drive.log", "w", encoding="utf-8")
        cmd = [sys.executable, str(Path(__file__).resolve()), "drive", "--root", str(root),
               "--opensearch", str(args.opensearch.resolve()), "--bge", args.bge]
        return job, subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode

    with ThreadPoolExecutor(args.workers) as pool:
        for (event_id, arm), code in pool.map(child, jobs):
            print(f"{event_id} {arm}: exit {code}", flush=True)

    for event_id in args.event_ids:
        base = args.out / event_id
        questions = json.loads((base / "questions.json").read_text(encoding="utf-8"))
        info = json.loads((args.dail_runs / event_id / "prompts.json").read_text(encoding="utf-8"))
        rows = []
        with closing(connect(after_snapshot(info, args.dail_runs, event_id))) as db:
            for arm in args.arms:
                marker = base / arm / "result_dir.txt"
                if not marker.is_file():
                    continue
                result = base / arm / marker.read_text(encoding="utf-8").strip()
                votes = json.loads((result / "-vote.json").read_text(encoding="utf-8")) \
                    if (result / "-vote.json").is_file() else {}
                for i, q in enumerate(questions):
                    sql = votes.get(str(i), "")
                    rows.append({"question_id": q["question_id"], "arm": arm, "sample": 0,
                                 "status": q["status"], "outcome": q["outcome"],
                                 "exposed": bool(q["stale_examples"]), "sql": sql,
                                 **grade(db, q, sql or "SELECT"),
                                 "stale_ref": stale_reference(info["spec"], sql or "SELECT")})
        (base / "records.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{event_id}: graded {len(rows)} answers", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--opensearch", type=Path,
                        default=Path(__file__).resolve().parents[1] / "third_party/OpenSearch-SQL")
    common.add_argument("--bge", default="BAAI/bge-large-en-v1.5")
    common.add_argument("--env-file", type=Path, default=Path(".env"))
    common.add_argument("--max-tokens", type=int, default=800)
    common.add_argument("--request-timeout", type=float, default=180)
    p = sub.add_parser("prepare", parents=[common])
    p.add_argument("--bird", type=Path, required=True)
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--dail-runs", type=Path, required=True, help="run_dail_sql.py prepare output")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--scope", choices=("all", "touched", "exposed", "harm", "controls"),
                   default="harm")
    p.add_argument("--limit", type=int)
    p.add_argument("event_ids", nargs="+")
    r = sub.add_parser("run", parents=[common])
    r.add_argument("--dail-runs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    r.add_argument("--workers", type=int, default=4, help="Concurrent pipeline processes")
    r.add_argument("event_ids", nargs="+")
    d = sub.add_parser("drive", parents=[common])
    d.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()

    from runtime import load_env
    if args.env_file.is_file():
        load_env(args.env_file)
    if not all(os.getenv(k) for k in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY")):
        parser.error("Set LLM_API_KEY, LLM_MODEL, and LLM_BASE_URL in .env or the environment")
    os.environ.setdefault("OPENSEARCH_MAX_TOKENS", str(args.max_tokens))
    os.environ.setdefault("OPENSEARCH_REQUEST_TIMEOUT", str(args.request_timeout))
    {"prepare": prepare, "run": run, "drive": drive}[args.command](args)


if __name__ == "__main__":
    main()
