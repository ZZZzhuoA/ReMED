"""Build DAIL prompts, optionally call a model, and score a prepared case locally."""
import argparse
import base64
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile

from prepare_case import ROOT, read, write, sha
from remed import capture, maintain
from migrations.db import connect
from run_dail_sql import build_prompts, grade, link_schema, postprocess, reference_answers, stage
from runtime import request_completion

PREFIX = "/* Some SQL examples are provided based on similar problems: */\n"
START = "/* Answer the following: "
SEP = "\n\n"
DEFAULT_MODEL = "Qwen3.8-27B"
DEFAULT_ARMS = ["none", "stale", "local", "shared", "remed", "gold"]
ARMS = DEFAULT_ARMS + ["joint", "no_witness", "no_conflict", "table_pruned", "field_notes"]
SHARING_POLICY = "consensus-v1"
FROZEN_CONSENSUS_ARMS = {"remed", "shared", "field_notes"}


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def payload(text, model):
    result = dict(model=model, messages=[dict(role="user", content=text)],
                  temperature=0.0, max_tokens=4096)
    if not model.lower().startswith("mistral"):
        result["chat_template_kwargs"] = {"enable_thinking": False}
    return result


def frozen_hashes(cid):
    original = read(ROOT / "configs/holdout_request_hashes.json")[cid]
    manifest = read(ROOT / "configs/holdout_consensus.json")
    current = manifest["cases"][cid]
    if manifest.get("policy") != SHARING_POLICY or set(current) != FROZEN_CONSENSUS_ARMS:
        raise ValueError(f"Invalid {SHARING_POLICY} request fingerprints for {cid}")
    return {**original, **current}


def read_batch(folder):
    batch = read(folder / "prompts.json")
    if batch.get("sharing_policy") != SHARING_POLICY:
        affected = FROZEN_CONSENSUS_ARMS | {"table_pruned"}
        if any(affected.intersection(job) for job in batch["jobs"].values()):
            raise ValueError(f"Rebuild prompts in a fresh case directory for {SHARING_POLICY}")
    return batch


def empty_schema(path, target):
    with closing(connect(path)) as db, closing(sqlite3.connect(target)) as scratch:
        for (statement,) in db.execute(
            "SELECT sql FROM sqlite_schema WHERE type IN ('table','view') "
            "AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type, rowid"
        ):
            scratch.execute(statement)
        scratch.commit()


def native_examples(folder, case, tables, dail):
    # No test SQL is available to the generator or retriever.
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    sys.path.insert(0, str(dail.resolve()))
    history, questions = read(folder / "history.json"), read(folder / "questions.json")
    records = []
    for qid, item in history.items():
        records.append(dict(question_id=int(qid), question=item["question"], split="warmup",
                            before_sql=item["sql"], after_sql=item["sql"],
                            status="control", existence_check=None, evidence=""))
    for qid, text in questions.items():
        records.append(dict(question_id=int(qid), question=text, split="eval",
                            before_sql="SELECT 1", after_sql="SELECT 1",
                            status="control", existence_check=None, evidence=""))
    original = next(r for r in read(tables) if r["db_id"] == case["db"])
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        schema = root / "schema.sqlite"
        empty_schema(folder / "current.sqlite", schema)
        stage({"db_id": case["db"]}, records, schema, root / "bird", False, original)
        link_schema(root / "bird")
        ranks = case["ranking"]
        if ranks is None and len(history) == 1:
            ranks = {qid: list(history) for qid in questions}
        items = build_prompts(root, records, rankings=ranks)
    if {str(r["question_id"]) for r in items} != set(questions) or len(items) != len(questions):
        raise ValueError("DAIL changed the evaluation set")
    return items


def render(item, sqls, pools, hints=None, nt=None):
    """Replace SQL only, preserving the DAIL question headers and example order."""
    target, original = (item["prompts"][k] for k in ("none", "stale"))
    if not original.startswith(PREFIX) or not original.endswith(SEP + target):
        raise ValueError("Unexpected DAIL format")
    blocks = original[len(PREFIX):-len(SEP + target)].split(SEP + START)
    heads = [b.split(" */\n", 1)[0] + " */\n" for b in [blocks[0]] + [START+x for x in blocks[1:]]]
    rank = [str(i) for i in item["examples"]["stale"]]

    def parts(pool):
        return [h + pool.get(i, sqls[i]) for h, i in zip(heads, rank, strict=True)]

    def join(items):
        return PREFIX + SEP.join(items + [target])

    if join(parts({})) != original:
        raise ValueError("DAIL display and selected history differ")
    texts = {"none": target, "stale": original}
    texts.update({arm: join(parts(pool)) for arm, pool in pools.items()})
    if hints is not None:
        # Same tokenizer, note order and comparison budget as the registered C arm.
        budget = max(nt(texts["shared"]), nt(texts["remed"]))
        remaining = budget - nt(texts["shared"])
        values, selected = parts(pools["shared"]), []
        if remaining > 0:
            for j, i in enumerate(rank):
                for hint in hints.get(i, []):
                    add = "\n/* Current mapping: " + hint["text"] + " */"
                    cost = nt(values[j]+add) - nt(values[j])
                    if cost <= remaining:
                        values[j] += add
                        remaining -= cost
                        selected.append((j, add))
        while nt(join(values)) > budget:
            j, add = selected.pop()
            values[j] = values[j][:-len(add)]
        texts["field_notes"] = join(values)
    return texts


def prompts(args, case):
    folder = args.case
    if "replay" in case and set(args.arms) != {"none", "stale"}:
        raise ValueError("Use --arms none stale on the initial snapshot")
    items = native_examples(folder, case, args.tables, args.dail)
    ddl = items[0]["prompts"]["none"].split(START)[0]
    bank, profile = read(folder / "bank.json"), capture(folder / "current.sqlite")
    sqls = {i: v["sql"] for i, v in read(folder / "history.json").items()}
    pools = {}
    variants = set(args.arms) - {"none", "stale", "joint", "gold"}
    hints, nt = None, None
    if "field_notes" in variants:
        if not args.tokenizer:
            raise ValueError("Supply the local Qwen tokenizer.json for field_notes")
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        def nt(text):
            return len(tokenizer.encode(text, add_special_tokens=False).ids)
        # field_notes already computes the shared rewrites before generating its notes.
        variants.discard("shared")
        variants.add("remed")
    for name in sorted(variants):
        pool, info = maintain(bank, profile, ddl, variant=name)
        if name == "field_notes":
            pools["shared"] = pool
            hints = info["notes"]
        else:
            pools[name] = pool
    if "joint" in args.arms:
        pools["joint"] = read(folder / "joint.json")
    if "gold" in args.arms:
        pools["gold"] = read(folder / "oracle.json")
    jobs = {}
    for item in items:
        if item["prompts"]["none"].split(START)[0] != ddl:
            raise ValueError("Inconsistent current schema")
        rendered = render(item, sqls, pools, hints, nt)
        jobs[str(item["question_id"])] = {a: rendered[a] for a in args.arms}
    if case["frozen"]:
        expected = frozen_hashes(case["cid"])
        for arm in args.arms:
            got = digest({q: digest(payload(t[arm], args.model)) for q, t in jobs.items()})
            if got != expected.get(arm):
                raise ValueError(f"Frozen {arm} requests differ. Inspect the model, DDL and examples.")
    write(folder / "prompts.json", dict(cid=case["cid"], model=args.model,
                                       sharing_policy=SHARING_POLICY, jobs=jobs))
    print(f"Prepared {len(jobs)} questions for {len(args.arms)} arms")


def client(args, model, *, joint=False):
    max_tokens = 8192 if joint else 4096

    def request(messages):
        args.temperature = 0.0
        args.model = model
        args.disable_thinking = not model.lower().startswith("mistral")
        text, _, _ = request_completion(args, os.getenv("LLM_API_KEY", ""), messages, max_tokens)
        if joint:
            return re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.I).strip()
        return text
    return request


def joint(args):
    from joint_repair import describe, repair_joint
    def decode(x):
        return base64.b64decode(x["_blob"]) if set(x) == {"_blob"} else x
    folder = args.case
    if (folder / "joint.json").exists():
        raise FileExistsError("Joint already computed")
    conflicts = json.loads((folder / "conflicts.json").read_text(encoding="utf8"), object_hook=decode)
    fixes = {}
    if conflicts:
        with closing(connect(folder / "current.sqlite")) as db:
            schema = describe(db, [m["sql"] for m in conflicts])
            result = repair_joint(client(args, args.model, joint=True), db, schema, conflicts, 3)
            fixes = {str(m["question_id"]): f["sql"]
                     for m, f in zip(conflicts, result["memories"], strict=True) if f["sql"]}
    write(folder / "joint.json", fixes)


def infer(args, case):
    folder = args.case
    batch = read_batch(folder)
    if batch["cid"] != case["cid"] or set(batch["jobs"]) != set(read(folder / "questions.json")):
        raise ValueError("Wrong prompt batch")
    ask, predictions = client(args, batch["model"]), {}
    cache = folder / "responses"
    cache.mkdir(exist_ok=True)
    for q, jobs in batch["jobs"].items():
        predictions[q] = {}
        for arm, text in jobs.items():
            body = payload(text, batch["model"])
            path = cache / (digest(body) + ".json")
            if not path.exists():
                answer = postprocess(ask(body["messages"]))
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(answer), encoding="utf-8")
                tmp.replace(path)
            predictions[q][arm] = read(path)
    write(folder / "predictions.json", predictions)


def grade_predictions(snapshot, refs, predictions):
    labels = {}
    with closing(connect(snapshot)) as db:
        for q, ref in refs.items():
            truth = reference_answers(db, ref)
            labels[q] = {k: grade(db, ref, sql, truth)["label"] for k, sql in predictions[q].items()}
    return labels


def score(folder, replay=None):
    refs, predictions = read(folder / "references.json"), read(folder / "predictions.json")
    if set(refs) != set(predictions) or not refs:
        raise ValueError("Missing or extra evaluation questions")
    arms = set(next(iter(predictions.values())))
    if not arms or any(set(p) != arms for p in predictions.values()):
        raise ValueError("Incomplete comparison")
    if (folder / "prompts.json").exists():
        jobs = read_batch(folder)["jobs"]
        if set(jobs) != set(refs) or any(set(v) != arms for v in jobs.values()):
            raise ValueError("Prediction arms differ from the prompt batch")
    labels = grade_predictions(folder / "current.sqlite", refs, predictions)
    if replay is not None:
        if arms != {"none", "stale"} or sha(folder / "growth.sqlite") != replay:
            raise ValueError("Invalid snapshot controls or growth database")
        grown = grade_predictions(folder / "growth.sqlite", refs, predictions)
        labels = {q: {"L0_none": labels[q]["none"], "L0_valid": labels[q]["stale"],
                      "L3_none": grown[q]["none"], "L3_valid": grown[q]["stale"]} for q in refs}
        arms = set(next(iter(labels.values())))
    write(folder / "scores.json", labels)
    for arm in sorted(arms):
        c = Counter(row[arm] for row in labels.values())
        print(arm, f"{100*c['correct']/len(refs):.2f}%", dict(c))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("joint", "prompts", "infer", "score"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--case", type=Path, required=True, help="Output of prepare_case.py")
        if name in ("joint", "infer"):
            cmd.add_argument("--base-url", required=True)
            cmd.add_argument("--request-timeout", type=float, default=600)
        if name in ("joint", "prompts"):
            cmd.add_argument("--model", default=DEFAULT_MODEL)
        if name == "prompts":
            cmd.add_argument("--dail", type=Path, required=True)
            cmd.add_argument("--tables", type=Path, required=True)
            cmd.add_argument("--arms", nargs="+", choices=ARMS, default=DEFAULT_ARMS)
            cmd.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    case = read(args.case / "case.json")
    if sha(args.case / "current.sqlite") != case["snapshot"]:
        raise ValueError("Current database changed")
    if args.action == "score":
        score(args.case, case.get("replay"))
    elif args.action == "joint":
        joint(args)
    elif args.action == "prompts":
        prompts(args, case)
    else:
        infer(args, case)


if __name__ == "__main__":
    main()
