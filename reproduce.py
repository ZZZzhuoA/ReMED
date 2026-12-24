"""Recompute paper metrics from paired outcomes using only Python's standard library."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLASSES = ("correct", "execution_error", "silent_error")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["db"], row.get("cid", row.get("chain")), row["q"]


def unique(rows):
    keys = {key(r) for r in rows}
    require(len(keys) == len(rows), "Duplicate database, case, question")
    return keys


def summarize(rows, conditions, prefix=""):
    stats = []
    for arm in conditions:
        counts = Counter(r[prefix + arm] for r in rows)
        require(not set(counts).difference(CLASSES), f"Invalid labels in {arm}")
        stats.append(dict(arm=arm, n=len(rows), **{k: counts[k] for k in CLASSES},
                          ex=100 * counts["correct"] / len(rows)))
    return stats


def check_table(rows, file, prefix=""):
    ref = read("results/" + file)
    stats = summarize(rows, [r["arm"] for r in ref], prefix)
    for got, want in zip(stats, ref, strict=True):
        for k in ("n", *CLASSES):
            require(got[k] == int(want[k]), f"{file} {want['arm']} {k} mismatch")
        require(math.isclose(got["ex"], float(want["ex"]), abs_tol=1e-7), file)
    return stats


def holdout():
    rows = read("results/holdout/07_logical44_outcomes.csv")
    members = read("configs/holdout_members.csv")
    require(unique(rows) == unique(members), "Membership differs from the frozen cohort")
    snap = json.loads((ROOT / "configs/holdout_snapshots.json").read_text())
    histories = json.loads((ROOT / "configs/holdout_histories.json").read_text())
    require(set(histories) == set(snap) and sum(map(len, histories.values())) == 13398,
            "Unexpected history size")
    require(len(rows) == 27259 and len(snap) == 264 and
            set(snap) == {r["cid"] for r in rows}, "Unexpected holdout size")
    targets = defaultdict(set)
    history = defaultdict(set)
    for r in members:
        targets[r["chain"]].add(r["q"])
        rank = r["ranking"].split("|")
        require(len(set(rank)) == len(rank) <= 7 and all(rank), "Invalid ranking")
        history[r["chain"]].update(rank)
    require(all(history[c].issubset(histories[c]) and q.isdisjoint(histories[c])
                for c, q in targets.items()), "Unregistered history or history/test leak")
    main = check_table(rows, "evaluation/main.csv", "D3_")
    check_table(rows, "holdout/07_logical44_results.csv")
    dbs = defaultdict(Counter)
    for r in rows:
        a = r["D3_stale"] == "correct"
        b = r["D3_table_scope"] == "correct"
        dbs[r["db"]].update(n=1, wins=int(b and not a), losses=int(a and not b))
    by_db = []
    for db, c in sorted(dbs.items()):
        delta = c["wins"] - c["losses"]
        by_db.append(dict(db=db, **c, delta=delta, pp=100 * delta / c["n"]))
    require(len(by_db) == 44, "Holdout database count")
    reference = {r["db"]: r for r in read("results/holdout/08_gain_by_database.csv")}
    for r in by_db:
        require(all(int(reference[r["db"]][k]) == r[k] for k in ("n", "wins", "losses", "delta")),
                "Database transition counts differ")
    return main, by_db


def transfer():
    groups = defaultdict(list)
    frozen = json.loads((ROOT / "configs/transfer.json").read_text(encoding="utf8"))
    for r in read("results/evaluation/transfer_pairs.csv"):
        groups[r["scope"]].append(r)
    ref = read("results/evaluation/transfer.csv")
    require(set(groups) == {r["scope"] for r in ref} and len(ref) == 14, "Transfer scopes")
    membership = {}
    report = []
    for r in ref:
        subset = groups[r["scope"]]
        ids = unique(subset)
        group = (r["source"], r["system"], r["steps"])
        require(membership.setdefault(group, ids) == ids, "Unmatched model cohorts")
        require(len(ids) == int(r["n"]), r["scope"])
        if r["system"] == "DAIL-SQL":
            plan = frozen[r["source"][0] + r["steps"]]
            require(ids == {(case["db"], cid, q) for cid, case in plan.items()
                            for q in case["tests"]}, "Transfer IDs differ from the manifest")
            require(all(set(x["history"]).isdisjoint(x["tests"]) for x in plan.values()),
                    "Transfer history overlaps evaluation")
        out = {"scope": r["scope"], "n": len(subset)}
        for arm in ("none", "stale", "joint", "local", "shared", "gold"):
            if r[arm]:
                out[arm] = summarize(subset, [arm])[0]["ex"]
                require(math.isclose(out[arm], float(r[arm]), abs_tol=1e-6), r["scope"] + arm)
            else:
                out[arm] = ""
        report.append(out)
    return report


def diagnostics():
    config = json.loads((ROOT / "configs/bird.json").read_text(encoding="utf8"))
    expected = config["dev_diagnostic"]
    coverage = read("results/benchmark/operator_coverage.csv")
    require(len(coverage) == 15, "Operator coverage")
    for column, field in [("generated_events", "candidates"), ("frozen_events", "events"),
                          ("new_pairs", "pairs")]:
        require(sum(int(row[column]) for row in coverage) == expected[field], field)
    effects = json.loads((ROOT / "results/empirical_evidence/dail_runs__analysis_qwen.json")
                         .read_text(encoding="utf-8"))
    summary = []
    for part, desc, count in (("all", "all", expected["pairs"]),
                              ("harm", "at_risk", expected["at_risk"]),
                              ("harm", "at_risk_silent_changes", 1259)):
        data = effects[part]["静默类" if count == 1259 else "总体"]
        require(data["n"] == count, "Diagnostic count")
        item = dict(group=desc, n=count)
        for arm in ("none", "stale", "checked", "repaired"):
            item[arm] = round(100 * data["acc_" + arm][0], 2)
        summary.append(item)
    depth = read("results/evaluation/depth.csv")
    cells = {(x["side"], x["arm"], int(x["step"])) for x in depth}
    require(len(depth) == len(cells) == 30, "Depth grid")
    for row in depth:
        require(int(row["n"]) == 3623 and math.isclose(float(row["EX"]),
                100 * int(row["correct"]) / int(row["n"])), "Depth counts")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional directory for recomputed CSV files")
    args = parser.parse_args()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    results, dbs = holdout()
    dev = read("results/evaluation/development_pairs.csv")
    require(len(unique(dev)) == 8764, "Development size")
    require({r["db"] for r in dev}.isdisjoint(r["db"] for r in dbs), "Database split overlap")
    ablation = check_table(dev, "evaluation/ablation.csv")
    external = transfer()
    empirical = diagnostics()
    print(f"{'Method':<19} {'Correct':>7} {'Failed':>7} {'Silent':>7} {'EX %':>7}")
    for r in results:
        label = "ReMED" if r["arm"] == "table_scope" else r["arm"]
        print(f"{label:<19} {r['correct']:7} {r['execution_error']:7} {r['silent_error']:7} {r['ex']:7.2f}")
    wins, losses = (sum(r[k] for r in dbs) for k in ("wins", "losses"))
    n = sum(r["n"] for r in dbs)
    print(f"ReMED vs Stale: {wins} corrected, {losses} regressed, "
          f"{100*(wins-losses)/n:+.2f} pp, improved on {sum(r['delta']>0 for r in dbs)}/{len(dbs)} databases")
    print(f"Verified {len(dev)} development pairs and {len(external)} transfer settings.")
    print("Checked diagnostic aggregates for 228 events and 30 fixed/growth depth cells.")
    if args.out:
        out = args.out.resolve()
        if any(out.is_relative_to(ROOT / folder) for folder in ("results", "configs")):
            parser.error("Choose a directory outside the archived inputs")
        out.mkdir(parents=True, exist_ok=True)
        for name, table in [("main", results), ("by_database", dbs),
                            ("ablation", ablation), ("transfer", external),
                            ("diagnostic_aggregates", empirical)]:
            with (out / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)


if __name__ == "__main__":
    main()
