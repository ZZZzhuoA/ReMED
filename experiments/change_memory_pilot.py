"""Joint repair with execution feedback. History observations only."""
import re
import sqlglot
from sqlglot import exp

from migrations.db import columns, quote, run, tables
from sql_utils import equivalent


SYSTEM = ("You are an SQL expert maintaining a store of past Text-to-SQL experiences for a "
          "SQLite database. The database may have changed since the experiences were recorded.")
SAMPLE_ROWS, PROFILE_VALUES, PREVIEW_ROWS, CELL = 3, 12, 5, 60
FENCE = re.compile(r"```(?:sql|sqlite)?\s*\n?([\s\S]*?)```", re.I)


def cell(value):
    text = repr(value) if isinstance(value, str) else str(value)
    return text if len(text) <= CELL else text[:CELL] + "..."


def preview(rows, error=None):
    if error:
        return f"error: {error}"
    shown = "; ".join("(" + ", ".join(cell(v) for v in row) + ")" for row in rows[:PREVIEW_ROWS])
    more = f" ... {len(rows)} rows in total" if len(rows) > PREVIEW_ROWS else ""
    return f"{len(rows)} rows: {shown}{more}" if rows else "0 rows"


def column_names(sql):
    try:
        return {c.name.casefold() for c in sqlglot.parse_one(sql, read="sqlite").find_all(exp.Column)}
    except sqlglot.errors.SqlglotError:
        return set()


def describe(db, sqls):
    """CREATE statements, sample rows, and value profiles of columns the SQL mentions."""
    mentioned = set().union(*(column_names(s) for s in sqls)) if sqls else set()
    parts = []
    for table in tables(db):
        create = db.execute("SELECT sql FROM sqlite_schema WHERE name = ?", (table,)).fetchone()[0]
        lines = [create.strip()]
        rows, _, error = run(db, f"SELECT * FROM {quote(table)} LIMIT {SAMPLE_ROWS}")
        if not error and rows:
            lines.append("Sample rows: " + preview(rows).split(": ", 1)[1])
        for info in columns(db, table):
            if info["name"].casefold() not in mentioned:
                continue
            name = quote(info["name"])
            rows, _, error = run(db, f"SELECT {name}, COUNT(*) FROM {quote(table)} GROUP BY 1 "
                                     f"ORDER BY 2 DESC LIMIT {PROFILE_VALUES}")
            if not error:
                lines.append(f"Frequent values of {table}.{info['name']}: "
                             + ", ".join(f"{cell(v)} x{n}" for v, n in rows))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def first_sql(text):
    match = FENCE.search(text)
    return (match[1] if match else text).strip()


def check(db, memory, sql):
    rows, _, error = run(db, sql) if sql else (None, set(), "empty rewrite")
    ok = not error and equivalent(memory["recorded"], rows, memory["sql"])
    return ok, rows, error


def experience(i, m):
    return (f"Experience {i}\nQuestion: {m['question']}\nRecorded SQL:\n{m['sql']}\n"
            f"Recorded result: {preview(m['recorded'])}\n"
            f"Current result of the recorded SQL: {preview(m['now'], m['now_error'])}")


# Prompt variants. "event": one change explains the conflicts (section 10, 2026-11-28 14:05).
# "chain": several changes and new rows (section 10, 2026-11-29 18:00); the model may keep a
# rewrite whose result differs from the recorded one, and a rewrite it repeats is final.
GROWTH = ("Since then the database may have gone through several changes and new rows may "
          "have been added, so a correct answer today can differ from the recorded one.")
PROMPTS = {
    "event": {
        "single": ("This past experience no longer reproduces its recorded result on the current "
                   "database. It was correct when recorded and the question's intent has not "
                   "changed."),
        "single_task": "Rewrite the SQL so that it answers the same question on the current database.",
        "single_retry": "which still differs from the recorded result. Revise it.",
        "joint": ("These past experiences no longer reproduce their recorded results on the current "
                  "database. Each was correct when recorded and no question's intent has changed, so "
                  "one change to the database most likely explains all of them."),
        "joint_task": ("First write \"Change:\" followed by one or two sentences describing the single "
                       "database change that explains every conflict. Then, for each experience, write "
                       "\"Experience N:\" followed by the rewritten SQL in a ```sql block, applying that "
                       "change consistently."),
        "joint_retry": ("These rewrites still differ from the recorded results:\n{failures}\n\n"
                        "Revise the change note if needed, then give rewrites for these experiences "
                        "only, in the same format."),
    },
    "chain": {
        "single": ("This past experience no longer reproduces its recorded result on the current "
                   "database. It was correct when recorded and the question's intent has not "
                   "changed. " + GROWTH),
        "single_task": ("Rewrite the SQL so that it answers the same question on the current "
                        "database; if the recorded SQL still answers it correctly, repeat it unchanged."),
        "single_retry": ("which differs from the recorded result. If the difference comes only from "
                         "rows added since then, repeat the same SQL; otherwise revise it."),
        "joint": ("These past experiences no longer reproduce their recorded results on the current "
                  "database. Each was correct when recorded and no question's intent has changed. "
                  + GROWTH),
        "joint_task": ("First write \"Change:\" followed by a few sentences describing the database "
                       "changes that explain the conflicts. Then, for each experience, write "
                       "\"Experience N:\" followed by the rewritten SQL in a ```sql block, applying "
                       "those changes consistently; if an experience's recorded SQL still answers its "
                       "question correctly, repeat it unchanged."),
        "joint_retry": ("These rewrites differ from the recorded results:\n{failures}\n\n"
                        "If a difference comes only from rows added since then, repeat that SQL "
                        "unchanged; otherwise revise it. Revise the change note if needed, then give "
                        "rewrites for these experiences only, in the same format."),
    },
}


def same_sql(a, b):
    return " ".join(a.split()).rstrip(";") == " ".join(b.split()).rstrip(";")


def parse_joint(text, count):
    note = re.search(r"Change:\**\s*([\s\S]*?)(?=\n\s*\**Experience\s+\d+|\Z)", text, re.I)
    sqls = {}
    pieces = re.split(r"\n\s*\**Experience\s+(\d+)\s*:?\**", "\n" + text, flags=re.I)
    for number, body in zip(pieces[1::2], pieces[2::2]):
        if 1 <= int(number) <= count and FENCE.search(body):
            sqls.setdefault(int(number), first_sql(body))
    return (note[1].strip() if note else ""), sqls


def repair_joint(model, db, schema, memories, rounds, variant="event", changes=""):
    """changes: a known change log placed after the schema (the change-log control)."""
    text, log = PROMPTS[variant], []
    listing = "\n\n".join(experience(i, m) for i, m in enumerate(memories, 1))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": (
        f"Current database:\n\n{schema}\n\n{changes + chr(10) * 2 if changes else ''}"
        f"{text['joint']}\n\n{listing}\n\n{text['joint_task']}")}]
    note, sqls, results = "", {}, {}
    todo = list(range(1, len(memories) + 1))
    for _ in range(rounds):
        reply = model(messages, log)
        new_note, new_sqls = parse_joint(reply, len(memories))
        note = new_note or note
        settled = set()
        for i in todo:
            if i in new_sqls:
                if variant == "chain" and i in sqls and same_sql(new_sqls[i], sqls[i]):
                    settled.add(i)
                sqls[i] = new_sqls[i]
            results[i] = check(db, memories[i - 1], sqls.get(i, ""))
        todo = [i for i in todo if not results[i][0] and i not in settled]
        if not todo:
            break
        failures = "\n".join(f"Experience {i}: your SQL returned "
                             f"{preview(results[i][1], results[i][2])}" for i in todo)
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content":
                      text["joint_retry"].format(failures=failures)}]
    return {"note": note, "calls": log,
            "memories": [{"sql": sqls.get(i, ""), "verified": results[i][0]}
                         for i in range(1, len(memories) + 1)]}
