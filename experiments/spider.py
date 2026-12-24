"""Convert official Spider 1.0 inputs after database and question overlap checks."""
from contextlib import closing
from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil

PREFIX = 'spider-supplement:42:'


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def order(value):
    import hashlib
    return hashlib.sha256((PREFIX + str(value)).encode()).hexdigest()


def norm_name(value):
    return re.sub(r'[^a-z0-9]', '', str(value).casefold())


def schema_signature(path):
    from migrations.db import connect, tables, columns
    parts, names, fields = [], set(), set()
    with closing(connect(path)) as db:
        for table in tables(db):
            t = norm_name(table)
            names.add(t)
            cols = []
            for c in columns(db, table):
                name = norm_name(c['name'])
                fields.add(t + '.' + name)
                cols.append(name)
            parts.append((t, sorted(cols)))
    return {'schema_sha256': digest(sorted(parts)), 'tables': sorted(names), 'fields': sorted(fields)}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def overlap(left, right):
    if left.get('file_sha256') and left['file_sha256'] == right.get('file_sha256'):
        return 'identical_sqlite_bytes'
    if left['schema_sha256'] == right['schema_sha256']:
        return 'identical_normalized_table_columns'
    if jaccard(left['tables'], right['tables']) >= .75 and jaccard(left['fields'], right['fields']) >= .85:
        return 'high_table_column_overlap'
    return None


def pair_key(question, sql):
    import sqlglot
    q = ' '.join(re.findall(r'\w+', question.casefold()))
    try:
        query = sqlglot.parse_one(sql, read='sqlite').sql(dialect='sqlite', normalize=True)
    except (sqlglot.errors.SqlglotError, ValueError):
        query = ' '.join(sql.split())
    return digest([q, query])


def convert(source, bird_train, bird_dev, inputs):
    if inputs.exists():
        raise FileExistsError("Use a fresh output directory")
    originals = {t["db_id"]: t for t in read(source / "tables.json")}
    bird_questions = [bird_train / "train.json", bird_dev / "dev.json"]
    bird = []
    for base, split in ((bird_train, "train"), (bird_dev, "dev")):
        expected = {item["db_id"] for item in read(base / (split + ".json"))}
        if not expected:
            raise ValueError("Empty BIRD question file")
        for name in sorted(expected):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError("Invalid database ID")
            path = base / (split + "_databases") / name / (name + ".sqlite")
            bird.append({"db_id": name, "file_sha256": sha(path), **schema_signature(path)})
    bird_pairs = {pair_key(q['question'], q['SQL']) for p in bird_questions for q in read(p)}
    raw = [(name, i, q) for name in ('train_spider.json', 'dev.json') for i, q in enumerate(read(source / name))]
    by_db = {}
    for name, i, q in raw:
        by_db.setdefault(q['db_id'], []).append((name, i, q))
    audit, adapted, mapping, candidates = [], [], [], []
    for db in sorted(by_db, key=order):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', db):
            raise ValueError('Unsafe database id')
        path = source / 'database' / db / (db + '.sqlite')
        if not path.exists() or db not in originals:
            raise ValueError('Source database or table metadata missing: ' + db)
        h = sha(path)
        signature = {'file_sha256': h, **schema_signature(path)}
        matches = [{'db_id': b['db_id'], 'reason': reason} for b in bird if (reason := overlap(signature, b))]
        row = {'db_id': db, 'source_questions': len(by_db[db]), 'matches_bird': matches,
               'question_pair_duplicates': 0, 'eligible_input': False, 'source_sha256': h}
        if not matches:
            kept = []
            for filename, position, q in by_db[db]:
                if pair_key(q['question'], q['query']) in bird_pairs:
                    row['question_pair_duplicates'] += 1
                    continue
                qid = 1000000 + len(adapted)
                entry = {'db_id': db, 'question_id': qid, 'question': q['question'], 'SQL': q['query'], 'evidence': ''}
                adapted.append(entry)
                kept.append(entry)
                mapping.append({'question_id': qid, 'source_file': filename, 'source_position': position,
                                'db_id': db, 'source_question_sql_sha256': digest([q['question'], q['query']])})
            row['remaining_questions'] = len(kept)
            if kept:
                candidates.append(db)
                row['eligible_input'] = True
        audit.append(row)
    inputs.mkdir(parents=True)
    write(inputs / 'train.json', adapted)
    write(inputs / 'train_tables.json', [originals[d] for d in candidates])
    write(inputs / 'question_provenance.json', mapping)
    for db in candidates:
        dest = inputs / 'train_databases' / db / (db + '.sqlite')
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / "database" / db / (db + ".sqlite"), dest)
    write(inputs / "overlap_audit.json", audit)
    print(f"Retained {len(adapted)} questions across {len(candidates)} databases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "bird-train", "bird-dev", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    convert(args.source, args.bird_train, args.bird_dev, args.out)
