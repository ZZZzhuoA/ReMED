"""Draw single-column ReMED outcome and snapshot figures from the frozen BIRD holdout."""
import csv
import hashlib
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "holdout"
OUT = ROOT / "evaluation_figures"
PAIRS = "07_logical44_outcomes.csv"
EXPECTED = "25cd91ba97c52b5c0d69991535137b6508751d5912580f0745d13055f1bd58a5"
BASE, METHOD = "D3_stale", "D3_table_scope"

os.environ.setdefault("MPLCONFIGDIR", str(ROOT.parent / ".mpl"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import StrMethodFormatter

BLUE, CORAL = "#5B79A4", "#E7AA95"
INK, GRID = "#253440", "#E4E7EB"


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def summarize():
    assert hashlib.sha256((DATA / PAIRS).read_bytes()).hexdigest() == EXPECTED
    records, transitions, seen = defaultdict(Counter), Counter(), set()
    snapshots = ("L0_none", "L0_valid", "L3_none", "L3_valid", "D3_none", BASE)
    maintenance = (BASE, "D3_joint", "D3_field_notes", METHOD, "D3_gold")
    totals = {arm: Counter() for arm in dict.fromkeys(snapshots + maintenance)}
    for row in read(PAIRS):
        key = row["db"], row["cid"], row["q"]
        assert key not in seen
        seen.add(key)
        for arm, counts in totals.items():
            counts[row[arm]] += 1
        a, b = row[BASE], row[METHOD]
        transitions[a, b] += 1
        d = records[row["db"]]
        d["n"] += 1
        d["wins"] += a != "correct" and b == "correct"
        d["losses"] += a == "correct" and b != "correct"

    assert len(records) == 44 and len(seen) == 27259
    ranks = []
    for name, counts in records.items():
        pp = 100 * (counts["wins"] - counts["losses"]) / counts["n"]
        ranks.append((pp, name))
    ranks.sort()
    archived = {r["db"]: r for r in read("08_gain_by_database.csv")}
    assert archived.keys() == records.keys()
    for pp, name in ranks:
        assert math.isclose(pp, float(archived[name]["pp"]))
        assert all(records[name][key] == int(archived[name][key]) for key in ("n", "wins", "losses"))

    errors = ("silent_error", "execution_error")
    for row in read("08_transitions.csv"):
        if row["baseline"] == BASE:
            for label in ("correct", *errors):
                assert transitions[row["baseline_label"], label] == int(row["B_" + label])
    # A swap between two wrong outcomes is neither a correction nor a regression.
    fixed = [transitions[t, "correct"] for t in errors]
    introduced = [transitions["correct", t] for t in errors]
    pooled = 100 * (sum(fixed) - sum(introduced)) / len(seen)
    contrast = next(r for r in read("07_contrasts.csv") if (r["a"], r["b"]) == (METHOD, BASE))
    assert math.isclose(pooled, float(contrast["pp"]))
    assert sum(fixed) == int(contrast["wins"]) and sum(introduced) == int(contrast["losses"])
    # Panel (a) ends and panel (b) begins with the same original memory on D3.
    summary = {r["arm"]: r for r in read("07_logical44_results.csv")}
    ex = {}
    for arm, counts in totals.items():
        saved = summary[arm]
        assert sum(counts.values()) == int(saved["n"]) == len(seen)
        assert all(counts[k] == int(saved[k]) for k in ("correct", *errors))
        ex[arm] = 100 * counts["correct"] / len(seen)
        assert math.isclose(ex[arm], float(saved["ex"]))
    outcomes = [p for p, _ in ranks], pooled, fixed, introduced
    return outcomes, [ex[k] for k in snapshots], [ex[k] for k in maintenance]


def setup_style():
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        font = "Arial"
    except ValueError:
        font = "DejaVu Sans"
    mpl.rcParams.update({
        "font.family": font, "font.size": 7, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.55,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "remed-holdout-outcomes",
    })


def draw(gains, pooled, fixed, introduced):
    fig = plt.figure(figsize=(85 / 25.4, 46.5 / 25.4), dpi=300)
    a = fig.add_axes([0.105, 0.193, 0.379, 0.676])
    b = fig.add_axes([0.64, 0.193, 0.354, 0.676])
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, linewidth=0.48)
        ax.tick_params(axis="x", length=0, pad=3.4)
        ax.tick_params(axis="y", width=0.5, length=2.0, pad=2.3)

    a.set_title("(a) Database gains", loc="left", pad=6, fontweight="bold")
    a.set(xlim=(0, len(gains) + 1), ylim=(-5, 45), yticks=[-5, 0, 10, 20, 30, 40],
          xticks=[1, 11, 22, 33, 44], ylabel="EX difference (pp)")
    a.set_xlabel("Database rank", labelpad=2.3)
    a.bar(range(1, len(gains) + 1), gains, width=0.8, linewidth=0,
          color=[BLUE if v >= 0 else CORAL for v in gains])
    a.axhline(0, color=INK, linewidth=0.55)
    a.axhline(pooled, color=INK, linewidth=0.7, linestyle=(0, (3, 1.7)))
    a.text(1.6, pooled + 1.7, f"Pooled +{pooled:.2f}", va="bottom", fontsize=6.7)

    b.set_title("(b) Errors by type", loc="left", pad=6, fontweight="bold")
    b.set(xlim=(-0.55, 1.55), ylim=(0, 2750), yticks=[0, 1000, 2000], ylabel="Pairs")
    b.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    b.set_xticks([0, 1], ["Silent\nerrors", "Execution\nfailures"])
    for values, offset, color, label in [(fixed, -0.19, BLUE, "Corrected"),
                                          (introduced, 0.19, CORAL, "Introduced")]:
        bars = b.bar([offset, 1 + offset], values, width=0.33, color=color,
                     edgecolor=INK, linewidth=0.4, label=label)
        b.bar_label(bars, labels=[f"{v:,}" for v in values], padding=1.5, fontsize=6.7)
    b.legend(loc="upper right", fontsize=6.4, handlelength=1.0, handletextpad=0.45,
             borderaxespad=0, borderpad=0.25, labelspacing=0.45)
    return fig


def draw_accuracy(snapshots, maintenance):
    """Compare matched EX scores with a common zero baseline and column width."""
    fig = plt.figure(figsize=(85 / 25.4, 46.5 / 25.4), dpi=300)
    a = fig.add_axes([0.133, 0.197, 0.352, 0.573])
    b = fig.add_axes([0.637, 0.197, 0.352, 0.681])
    for ax in (a, b):
        ax.set_xlim(0, 84)
        ax.set_xticks([0, 20, 40, 60])
        ax.spines["bottom"].set_bounds(0, 60)
        ax.set_xlabel("EX (%)", labelpad=2.1, x=30 / 84)
        ax.tick_params(axis="x", length=2, pad=2.4, width=0.5)
        ax.tick_params(axis="y", length=0, pad=3)
        # Keep the right edge clear for the labels on near-60% bars.
        for tick in (20, 40):
            ax.axvline(tick, color=GRID, linewidth=0.48, zorder=0)
    for left, title in [(0.015, "(a) Database snapshots"), (0.535, "(b) Memory maintenance")]:
        fig.text(left, 0.963, title, ha="left", va="top", fontweight="bold", fontsize=7.5)

    a.set_yticks([0, 1, 2], ["Initial", "Growth", "Migrated"])
    a.set_ylim(2.5, -0.5)
    for i, (label, color) in enumerate([("None", "#AAB3C5"), ("Original", CORAL)]):
        rows = [j + (i - 0.5) * 0.37 for j in range(3)]
        bars = a.barh(rows, snapshots[i::2], height=0.31, color=color,
                      edgecolor=INK, linewidth=0.4, label=label)
        a.bar_label(bars, fmt="%.2f", fontsize=6.4, padding=1.8)
    a.legend(loc="lower center", bbox_to_anchor=(0.33, 1.035), ncol=2,
             fontsize=6.5, handlelength=1.15, handletextpad=0.5, columnspacing=1.2,
             borderaxespad=0, borderpad=0.1)

    b.set_yticks(range(5), ["Stale", "Joint", "Notes (C)", "ReMED", "Gold"])
    b.set_ylim(4.5, -0.5)
    bars = b.barh(range(5), maintenance, height=0.58, edgecolor=INK, linewidth=0.4,
                  color=[CORAL, "#AAB3C5", "#A7CDD0", BLUE, "white"])
    bars[-1].set_hatch("////")
    b.bar_label(bars, fmt="%.2f", fontsize=6.4, padding=1.8)
    return fig


def export(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        box = t.get_window_extent(renderer)
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), t.get_text()
        for other, prior in bounds:
            assert not box.overlaps(prior), (t.get_text(), other)
        bounds.append((t.get_text(), box))
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    fig.savefig(OUT / f"{name}.png", dpi=400)
    text = ElementTree.parse(OUT / f"{name}.svg").findall(".//{*}text")
    assert len(text) >= len(bounds)
    plt.close(fig)


if __name__ == "__main__":
    values, snapshots, maintenance = summarize()
    setup_style()
    export(draw(*values), "outcomes")
    with mpl.rc_context({"svg.hashsalt": "remed-holdout-accuracy", "hatch.linewidth": 0.4}):
        export(draw_accuracy(snapshots, maintenance), "accuracy")
    print(f"Snapshot EX {snapshots}, maintenance EX {maintenance}")
    print(f"{len(values[0])} databases, {values[1]:+.2f} pp pooled, "
          f"corrected {values[2]}, introduced {values[3]}")
