#!/usr/bin/env python3
"""Generalization table for OpenSearch-SQL (analysis plan section 7, table 5).

Scope (section 10, 2026-11-25 22:40): the 95 silent-class events; harmed questions in the
none/stale/repaired treatments, frozen untouched controls in none/stale. Pooling and the
event-clustered bootstrap follow summarize_dail.py. DAIL-SQL (Qwen) is graded on exactly the
same questions with the same bootstrap draws, so the two systems can be compared pairwise.
An empty vote is a pipeline failure: counted as missing and left out of the denominators
(section 9).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize_dail import CLASSES, VISIBILITY, ci, pct, ratio

ARMS = ("none", "stale", "repaired")
SCOPE_ARMS = {"harm": ARMS, "controls": ("none", "stale")}
SYSTEMS = ("OpenSearch-SQL", "DAIL-SQL")
FIELDS = ("n", "correct", "silent_error", "execution_error", "ref_true", "ref_known",
          "copied_stale", "missing")
F = {name: i for i, name in enumerate(FIELDS)}
OPERATORS = VISIBILITY["静默类"]
UNITS = {**{op: (op,) for op in OPERATORS},
         "表示": CLASSES["表示"], "归属": CLASSES["归属"], "静默类": OPERATORS}
GAPS = {"harm": (("stale", "repaired"), ("stale", "none"), ("repaired", "none")),
        "controls": (("stale", "none"),)}


def read(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        rows[(r["question_id"], r["arm"])] = r
    return rows


def tally(rows, missing=lambda r: False):
    table = np.zeros((len(ARMS), len(FIELDS)))
    for r in rows:
        c = table[ARMS.index(r["arm"])]
        if missing(r):
            c[F["missing"]] += 1
            continue
        c[F["n"]] += 1
        c[F[r["label"]]] += 1
        if r.get("stale_ref") is not None:
            c[F["ref_known"]] += 1
            c[F["ref_true"]] += r["stale_ref"] is True
        c[F["copied_stale"]] += bool(r.get("copied_stale"))
    return table


def load(root, dail_runs, tag, exclude):
    """counts[system][event][scope]: array (arms, fields)."""
    counts = {system: {} for system in SYSTEMS}
    for scope in SCOPE_ARMS:
        for path in sorted(root.glob(f"{scope}/*/records.jsonl")):
            event = path.parent.name
            if event in exclude:
                continue
            ours = read(path)
            dail = read(dail_runs / event / f"records_{tag}.jsonl")
            counts["OpenSearch-SQL"].setdefault(event, {})[scope] = \
                tally(ours.values(), lambda r: not r["sql"])
            counts["DAIL-SQL"].setdefault(event, {})[scope] = tally(dail[key] for key in ours)
    return counts


def operator_draws(counts, scope, draws, seed):
    """draws[system][op]: point sums (arms, fields) and bootstrap sums (draws, arms, fields).
    Both systems share the resampled events."""
    rng = np.random.default_rng(seed)
    events = list(counts[SYSTEMS[0]])
    out = {system: {} for system in SYSTEMS}
    for op in OPERATORS:
        chosen = [e for e in events if e.split("__")[1] == op]
        if not chosen:
            continue
        picks = rng.integers(0, len(chosen), size=(draws, len(chosen)))
        weights = np.zeros((draws, len(chosen)))
        np.add.at(weights, (np.arange(draws)[:, None], picks), 1)
        for system in SYSTEMS:
            stack = np.stack([counts[system][e][scope] for e in chosen])
            out[system][op] = {"point": stack.sum(0), "events": len(chosen),
                               "boot": np.einsum("be,eaf->baf", weights, stack)}
    return out


def rate(s, arm, num, den):
    return ratio(s[..., ARMS.index(arm), F[num]], s[..., ARMS.index(arm), F[den]])


def summary(point, boot):
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return [round(float(point), 4), round(float(lo), 4), round(float(hi), 4)]


def unit_stats(draws, ops, arms):
    """Operator-equal means for one system; also returns raw accuracy draws per arm."""
    ops = [o for o in ops if o in draws]
    point = lambda fn: float(np.nanmean([fn(draws[o]["point"]) for o in ops]))
    acc = {arm: (point(lambda s, arm=arm: rate(s, arm, "correct", "n")),
                 np.nanmean(np.stack([rate(draws[o]["boot"], arm, "correct", "n")
                                      for o in ops]), axis=0)) for arm in arms}
    total = lambda arm, field: int(sum(draws[o]["point"][ARMS.index(arm), F[field]] for o in ops))
    result = {"operators": len(ops), "events": sum(draws[o]["events"] for o in ops),
              "n": total(arms[0], "n") + total(arms[0], "missing"),
              "missing": {arm: total(arm, "missing") for arm in arms}}
    for arm in arms:
        result[f"acc_{arm}"] = summary(*acc[arm])
        result[f"stale_ref_{arm}"] = round(point(lambda s: rate(s, arm, "ref_true", "ref_known")), 4)
        result[f"copied_{arm}"] = round(point(lambda s: rate(s, arm, "copied_stale", "n")), 4)
        errors = lambda s: ratio(s[ARMS.index(arm), F["silent_error"]],
                                 s[ARMS.index(arm), F["silent_error"]]
                                 + s[ARMS.index(arm), F["execution_error"]])
        result[f"silent_share_{arm}"] = round(point(errors), 4)
    return result, acc


def analyse(counts, draws_n, seed):
    report = {}
    for scope, arms in SCOPE_ARMS.items():
        draws = operator_draws(counts, scope, draws_n, seed)
        report[scope] = {}
        for name, ops in UNITS.items():
            entry, accs = {}, {}
            for system in SYSTEMS:
                entry[system], accs[system] = unit_stats(draws[system], ops, arms)
                for x, y in GAPS[scope]:
                    a, b = accs[system][x], accs[system][y]
                    entry[system][f"{x}-{y}"] = summary(a[0] - b[0], a[1] - b[1])
            os_, dail = (accs[s] for s in SYSTEMS)
            entry["OpenSearch-DAIL"] = {
                **{f"acc_{arm}": summary(os_[arm][0] - dail[arm][0], os_[arm][1] - dail[arm][1])
                   for arm in arms},
                **{f"{x}-{y}": summary((os_[x][0] - os_[y][0]) - (dail[x][0] - dail[y][0]),
                                       (os_[x][1] - os_[y][1]) - (dail[x][1] - dail[y][1]))
                   for x, y in GAPS[scope]}}
            report[scope][name] = entry
    return report


def integrity(root, logs, exclude):
    """Missing votes, truncated replies and few-shot parse failures per scope and arm."""
    out = {}
    for scope, arms in SCOPE_ARMS.items():
        events = [p.name for p in sorted((root / scope).iterdir())
                  if p.is_dir() and p.name not in exclude]
        out[scope] = {arm: {"truncated": sum(
            (root / scope / e / arm / "drive.log").read_text(errors="replace")
            .count("truncated reply") for e in events
            if (root / scope / e / arm / "drive.log").is_file())} for arm in arms}
    out["parse_failures"] = sum(p.read_text(errors="replace").count("Few-shot parse failed")
                                for p in sorted(logs.glob("*.log")))
    return out


def markdown(report, checks, title):
    sys_os, sys_dail = SYSTEMS
    lines = [f"# {title}", "",
             "准确率与差值单位为百分点；方括号是按事件聚类的配对 bootstrap 95% 区间，两个系统共用同一组重抽样。"
             "算子内按题合并，类别与总体按算子等权。DAIL-SQL 一行是 Qwen 版 DAIL-SQL 在完全相同的题上的结果。", "",
             "## 完整性", ""]
    for scope, arms in SCOPE_ARMS.items():
        s = report[scope]["静默类"][sys_os]
        lines.append(f"- {scope}：{s['n']} 题；" + "；".join(
            f"{arm} 组缺失 {s['missing'][arm]}、截断 {checks[scope][arm]['truncated']}"
            for arm in arms))
    lines += [f"- 示例改写失败（只展示原 SQL）：{checks['parse_failures']} 条",
              "- 截断数来自各组 drive.log；续跑的组只保留续跑部分的日志，因此是下限。", "",
              "## 受伤题", "",
              "| 单位 | 系统 | 事件 | 题 | 无记忆 | 过期记忆 | 修复记忆 | 过期−修复 | 过期−无记忆 "
              "| 过期组静默错误占比 | 过期组写出过期内容 | 无记忆组写出过期内容 | 过期组照抄旧答案 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, entry in report["harm"].items():
        for system in SYSTEMS:
            s = entry[system]
            lines.append(
                f"| {name} | {system} | {s['events']} | {s['n']} | {pct(s['acc_none'][0])} "
                f"| {pct(s['acc_stale'][0])} | {pct(s['acc_repaired'][0])} "
                f"| {ci(s['stale-repaired'])} | {ci(s['stale-none'])} "
                f"| {pct(s['silent_share_stale'])} | {pct(s['stale_ref_stale'])} "
                f"| {pct(s['stale_ref_none'])} | {pct(s['copied_stale'])} |")
    lines += ["", "## 对照题（未受影响）", "",
              "| 单位 | 系统 | 题 | 无记忆 | 过期记忆 | 过期−无记忆 |", "|---|---|---|---|---|---|"]
    for name, entry in report["controls"].items():
        for system in SYSTEMS:
            s = entry[system]
            lines.append(f"| {name} | {system} | {s['n']} | {pct(s['acc_none'][0])} "
                         f"| {pct(s['acc_stale'][0])} | {ci(s['stale-none'])} |")
    lines += ["", "## 系统差（OpenSearch-SQL − DAIL-SQL）", "",
              "| 单位 | 受伤题 过期记忆 | 受伤题 修复记忆 | 受伤题 过期−修复 | 受伤题 过期−无记忆 "
              "| 对照题 过期−无记忆 |", "|---|---|---|---|---|---|"]
    for name in UNITS:
        h, c = report["harm"][name]["OpenSearch-DAIL"], report["controls"][name]["OpenSearch-DAIL"]
        lines.append(f"| {name} | {ci(h['acc_stale'])} | {ci(h['acc_repaired'])} "
                     f"| {ci(h['stale-repaired'])} | {ci(h['stale-none'])} | {ci(c['stale-none'])} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("../opensearch_qwen"))
    parser.add_argument("--dail-runs", type=Path, default=Path("../dail_runs"))
    parser.add_argument("--tag", default="qwen", help="DAIL-SQL records_<tag>.jsonl")
    parser.add_argument("--logs", type=Path, default=Path("../logs/os_prepare"))
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude", nargs="*", default=[], help="Event ids left out (sensitivity)")
    parser.add_argument("--name", default="analysis")
    args = parser.parse_args()
    exclude = set(args.exclude)
    report = analyse(load(args.root, args.dail_runs, args.tag, exclude), args.draws, args.seed)
    checks = integrity(args.root, args.logs, exclude)
    report["integrity"] = checks
    report["excluded"] = sorted(exclude)
    (args.root / f"{args.name}.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    title = "OpenSearch-SQL 泛化结果" + (f"（去掉 {len(exclude)} 个事件）" if exclude else "")
    text = markdown(report, checks, title)
    (args.root / f"{args.name}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
