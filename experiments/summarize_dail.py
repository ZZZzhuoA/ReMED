#!/usr/bin/env python3
"""Summarize DAIL-SQL accuracy on the frozen single-change events.

Pool questions within each operator and weight operators equally across groups.
Resample events within each operator using paired draws across memory conditions.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from build_events import STALE

WORK = Path(__file__).resolve().parents[1] / "work"
ARMS = ("none", "stale", "checked", "repaired")
FIELDS = ("n", "correct", "silent_error", "execution_error", "ref_true", "ref_known",
          "copied_stale", "flagged")
F = {name: i for i, name in enumerate(FIELDS)}
SCOPES = {
    "harm": lambda r: r["status"] == "touched" and r["exposed"] and r["outcome"] in STALE,
    "untouched": lambda r: r["status"] == "control",
    "all": lambda r: True,
}
OPERATORS = ("S1", "S2", "S3", "S4", "S5", "D1", "D2", "D3", "D4", "D5", "R1", "A1",
             "N1", "N2", "N3")
# Report the paper's categories while retaining the event files' operator IDs.
CLASSES = {
    "Structure": ("S1", "S2", "S3", "S4"),
    "Representation": ("D1", "D2", "D3", "D5"),
    "Scope and Source": ("R1", "D4", "A1", "S5"),
    "Neutral": ("N1", "N2", "N3"),
}
VISIBILITY = {
    "Execution failures": CLASSES["Structure"],
    "Silent changes": ("S5", "D1", "D2", "D3", "D4", "D5", "R1", "A1"),
}


def load(runs, tag, event_weights=False, exclude=()):
    """counts[event][scope]: array (arms, fields). With `event_weights`, every event's
    counts are scaled to one question, so pooling averages per-event rates."""
    counts = {}
    for path in sorted(runs.glob(f"*/records_{tag}.jsonl")):
        if path.parent.name in exclude:
            continue
        rows = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows[(r["question_id"], r["arm"], r["sample"])] = r
        table = {s: np.zeros((len(ARMS), len(FIELDS))) for s in SCOPES}
        for r in rows.values():
            a = ARMS.index(r["arm"])
            for scope, keep in SCOPES.items():
                if not keep(r):
                    continue
                c = table[scope][a]
                c[F["n"]] += 1
                c[F[r["label"]]] += 1
                if r.get("stale_ref") is not None:
                    c[F["ref_known"]] += 1
                    c[F["ref_true"]] += r["stale_ref"] is True
                c[F["copied_stale"]] += bool(r.get("copied_stale"))
                c[F["flagged"]] += r["arm"] == "checked" and not r.get("reused_from")
        if event_weights:
            for scope, c in table.items():
                n = c[:, F["n"]:F["n"] + 1]
                table[scope] = np.divide(c, n, out=np.zeros_like(c), where=n > 0)
        counts[path.parent.name] = table
    return counts


def ratio(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def operator_draws(counts, scope, draws, seed):
    """Per operator: point sums (arms, fields) and bootstrap sums (draws, arms, fields)."""
    rng = np.random.default_rng(seed)
    out = {}
    for op in OPERATORS:
        events = [e for e in counts if e.split("__")[1] == op]
        stack = np.stack([counts[e][scope] for e in events])
        if stack[:, 0, F["n"]].sum() == 0:
            continue
        picks = rng.integers(0, len(events), size=(draws, len(events)))
        weights = np.zeros((draws, len(events)))
        np.add.at(weights, (np.arange(draws)[:, None], picks), 1)
        boot = np.einsum("be,eaf->baf", weights, stack)
        out[op] = {"point": stack.sum(0), "boot": boot, "events": len(events)}
    return out


METRICS = {
    "acc": lambda s, a: ratio(s[..., ARMS.index(a), F["correct"]], s[..., ARMS.index(a), F["n"]]),
    "silent_share": lambda s, a: ratio(s[..., ARMS.index(a), F["silent_error"]],
                                       s[..., ARMS.index(a), F["silent_error"]]
                                       + s[..., ARMS.index(a), F["execution_error"]]),
    "stale_ref": lambda s, a: ratio(s[..., ARMS.index(a), F["ref_true"]],
                                    s[..., ARMS.index(a), F["ref_known"]]),
    "copied": lambda s, a: ratio(s[..., ARMS.index(a), F["copied_stale"]],
                                 s[..., ARMS.index(a), F["n"]]),
}


def unit_stats(draws, ops):
    """Operator-equal means over `ops`, with point value and bootstrap draws."""
    ops = [o for o in ops if o in draws]
    if not ops:
        return None
    result = {"operators": len(ops), "events": sum(draws[o]["events"] for o in ops),
              "n": int(sum(draws[o]["point"][0, F["n"]] for o in ops))}

    def mean(fn):
        point = np.nanmean([fn(draws[o]["point"]) for o in ops])
        boot = np.nanmean(np.stack([fn(draws[o]["boot"]) for o in ops]), axis=0)
        return point, boot

    def summary(point, boot):
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        return [round(float(point), 4), round(float(lo), 4), round(float(hi), 4)]

    for arm in ARMS:
        result[f"acc_{arm}"] = summary(*mean(lambda s: METRICS["acc"](s, arm)))
        for name in ("silent_share", "stale_ref", "copied"):
            result[f"{name}_{arm}"] = round(float(np.nanmean(
                [METRICS[name](draws[o]["point"], arm) for o in ops])), 4)
    result["flagged"] = round(float(np.mean(
        [ratio(draws[o]["point"][ARMS.index("checked"), F["flagged"]],
               draws[o]["point"][0, F["n"]]) for o in ops])), 4)
    acc = {arm: mean(lambda s, arm=arm: METRICS["acc"](s, arm)) for arm in ARMS}
    for x, y in (("stale", "none"), ("stale", "repaired"), ("checked", "stale"),
                 ("repaired", "none")):
        result[f"{x}-{y}"] = summary(acc[x][0] - acc[y][0], acc[x][1] - acc[y][1])
    gap_point = acc["repaired"][0] - acc["stale"][0]
    gap_boot = acc["repaired"][1] - acc["stale"][1]
    gap_lo, gap_hi = np.nanpercentile(gap_boot, [2.5, 97.5])
    if gap_lo > 0 or gap_hi < 0:
        result["recovered"] = summary((acc["checked"][0] - acc["stale"][0]) / gap_point,
                                      (acc["checked"][1] - acc["stale"][1]) / gap_boot)
    else:
        result["recovered"] = None
    return result


def analyse(counts, draws_n, seed):
    report = {}
    for scope in SCOPES:
        draws = operator_draws(counts, scope, draws_n, seed)
        units = {op: [op] for op in OPERATORS}
        units.update(CLASSES)
        units.update(VISIBILITY)
        units["Overall"] = OPERATORS
        report[scope] = {name: stats for name, ops in units.items()
                         if (stats := unit_stats(draws, ops)) is not None}
    return report


def pct(v):
    return f"{100 * v:.1f}"


def ci(v):
    return f"{pct(v[0])} [{pct(v[1])}, {pct(v[2])}]"


def markdown(report, tag):
    lines = [f"# DAIL-SQL results ({tag})", "",
             "Rates are percentages and differences are in percentage points. Brackets show "
             "95% paired bootstrap intervals over events. Each operator receives equal weight.", ""]
    lines += ["## At-risk pairs", "",
              "| Group | Events | Pairs | None | Stale | Oracle | Stale − Oracle | Stale − None "
              "| Silent share of errors (Stale) | Stale references (Stale) | Stale references (None) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in report["harm"].items():
        lines.append(f"| {name} | {s['events']} | {s['n']} | {pct(s['acc_none'][0])} "
                     f"| {pct(s['acc_stale'][0])} | {pct(s['acc_repaired'][0])} "
                     f"| {ci(s['stale-repaired'])} | {ci(s['stale-none'])} "
                     f"| {pct(s['silent_share_stale'])} | {pct(s['stale_ref_stale'])} "
                     f"| {pct(s['stale_ref_none'])} |")
    lines += ["", "## Compilation filtering on at-risk pairs", "",
              "| Group | Prompts changed (%) | Stale | Checked | Oracle | Checked − Stale | Recovery (%) |",
              "|---|---|---|---|---|---|---|"]
    for name in (*VISIBILITY, *VISIBILITY["Execution failures"], *VISIBILITY["Silent changes"], "Overall"):
        s = report["harm"].get(name)
        if s:
            rec = ci(s["recovered"]) if s["recovered"] else "N/A (denominator interval includes zero)"
            lines.append(f"| {name} | {pct(s['flagged'])} | {pct(s['acc_stale'][0])} "
                         f"| {pct(s['acc_checked'][0])} | {pct(s['acc_repaired'][0])} "
                         f"| {ci(s['checked-stale'])} | {rec} |")
    lines += ["", "## Accuracy by evaluation subset", "",
              "| Subset | Pairs | None | Stale | Checked | Oracle | Stale − None |",
              "|---|---|---|---|---|---|---|"]
    for scope, label in (("all", "All pairs"), ("untouched", "Unaffected"), ("harm", "At risk")):
        s = report[scope]["Overall"]
        lines.append(f"| {label} | {s['n']} | {pct(s['acc_none'][0])} | {pct(s['acc_stale'][0])} "
                     f"| {pct(s['acc_checked'][0])} | {pct(s['acc_repaired'][0])} "
                     f"| {ci(s['stale-none'])} |")
    lines += ["", "## Neutral controls over all evaluation pairs", "",
              "| Operator | Pairs | None | Stale | Oracle | Stale − Oracle |", "|---|---|---|---|---|---|"]
    for name in (*CLASSES["Neutral"], "Neutral"):
        s = report["all"].get(name)
        if s:
            lines.append(f"| {name} | {s['n']} | {pct(s['acc_none'][0])} | {pct(s['acc_stale'][0])} "
                         f"| {pct(s['acc_repaired'][0])} | {ci(s['stale-repaired'])} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=WORK / "dail")
    parser.add_argument("--tag", default="qwen")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--event-weights", action="store_true",
                        help="Sensitivity analysis: weight events, not questions, within an operator")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="Sensitivity analysis: event ids left out")
    parser.add_argument("--suffix", default="", help="Appended to the output name")
    args = parser.parse_args()
    report = analyse(load(args.runs, args.tag, args.event_weights, set(args.exclude)),
                     args.draws, args.seed)
    name = (f"analysis_{args.tag}" + ("_event" if args.event_weights else "")
            + (f"_{args.suffix}" if args.suffix else ""))
    (args.runs / f"{name}.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    text = markdown(report, args.tag)
    (args.runs / f"{name}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
