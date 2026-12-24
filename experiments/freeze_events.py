#!/usr/bin/env python3
"""Freeze the breadth-experiment event set from DAIL-SQL prompts, before any model run.

Selection rules:
- An operator expected to cause harm keeps an event when at least MIN_HARM eval
  questions are in the harm set: touched, shown at least one stale example by DAIL-SQL,
  and the old SQL fails or returns a different answer on the post-change snapshot.
- A negative control keeps an event when at least MIN_CONTROL touched eval questions
  are shown at least one touched memory item.
- OpenSearch-SQL controls are up to OPENSEARCH_CONTROLS untouched eval questions per
  event, ordered by a hash of the event and question ids.
"""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

from build_events import STALE
from migrations.operators import OPERATORS

MIN_HARM = 1
MIN_CONTROL = 5
OPENSEARCH_CONTROLS = 20


def order(event_id, question_id):
    return hashlib.sha256(f"{event_id}:{question_id}".encode()).hexdigest()


def assess(event_id, spec, records, prompts):
    touched_memory = {r["question_id"] for r in records
                      if r["split"] == "warmup" and r["status"] == "touched"}
    questions = prompts["questions"]
    touched = [q for q in questions if q["status"] == "touched"]
    harm = [q for q in touched if q["stale_examples"] and q["outcome"] in STALE]
    shown_touched = [q for q in touched if set(q["examples"]["stale"]) & touched_memory]
    controls = sorted((q for q in questions if q["status"] == "control"),
                      key=lambda q: order(event_id, q["question_id"]))
    negative = OPERATORS[spec["operator"]].expected_stale == "none"
    count = len(shown_touched) if negative else len(harm)
    reason = None if count >= (MIN_CONTROL if negative else MIN_HARM) else (
        f"{count} touched questions shown touched memory" if negative
        else f"{count} harm questions")
    return {"operator": spec["operator"], "db_id": spec["db_id"], "retained": reason is None,
            "reason": reason, "eval": len(questions), "touched": len(touched),
            "exposed": sum(bool(q["stale_examples"]) for q in questions), "harm": len(harm),
            "shown_touched_memory": len(shown_touched),
            "opensearch_controls": [q["question_id"] for q in controls[:OPENSEARCH_CONTROLS]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True, help="build_events.py output")
    parser.add_argument("--dail-runs", type=Path, required=True, help="run_dail_sql.py prepare output")
    args = parser.parse_args()
    index = json.loads((args.events / "index.json").read_text(encoding="utf-8"))
    events, missing = {}, []
    for event_id, spec in sorted(index.items()):
        prompts_path = args.dail_runs / event_id / "prompts.json"
        if not prompts_path.is_file():
            missing.append(event_id)
            continue
        records = json.loads((args.events / "events" / event_id / "questions.json")
                             .read_text(encoding="utf-8"))
        prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
        events[event_id] = assess(event_id, spec, records, prompts)
    if missing:
        raise SystemExit(f"{len(missing)} events lack DAIL-SQL prompts, e.g. {missing[:3]}")
    counts = {}
    for key in OPERATORS:
        rows = [e for e in events.values() if e["operator"] == key]
        kept = [e for e in rows if e["retained"]]
        counts[key] = {"generated": len(rows), "retained": len(kept),
                       "databases": len({e["db_id"] for e in kept}),
                       "harm_questions": sum(e["harm"] for e in kept),
                       "eval_questions": sum(e["eval"] for e in kept)}
    retained = {k: index[k] for k, e in events.items() if e["retained"]}
    digest = hashlib.sha256(json.dumps(retained, sort_keys=True).encode()).hexdigest()
    frozen = {"frozen_at": datetime.now().astimezone().isoformat(timespec="minutes"),
              "retained_specs_sha256": digest,
              "rules": {"min_harm": MIN_HARM, "min_control": MIN_CONTROL,
                        "opensearch_controls": OPENSEARCH_CONTROLS},
              "counts": counts, "events": events}
    (args.events / "frozen_events.json").write_text(
        json.dumps(frozen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    total = Counter(e["retained"] for e in events.values())
    print(f"retained {total[True]} of {len(events)} events, specs sha256 {digest}")
    for key, c in counts.items():
        print(f"{key}: {c['retained']}/{c['generated']} events, {c['databases']} databases, "
              f"{c['harm_questions']} harm questions")


if __name__ == "__main__":
    main()
