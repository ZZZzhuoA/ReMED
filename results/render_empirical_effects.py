"""Plot seven diagnostic bars from frozen estimates; --preview leaves the manuscript assets unchanged."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "empirical_evidence" / "dail_runs__analysis_qwen.json"
OUT = ROOT / "empirical_figures"
SOURCE_SHA256 = "b8e3319d7c854204981e3904218b5c25b03a7b13fae84d9b7aef277130ee2e1b"

os.environ.setdefault("MPLCONFIGDIR", str(ROOT.parent / ".mpl"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.patches import Patch
import numpy as np

COLORS = {
    "None": "#AAB3C5",
    "Stale": "#E7AA95",
    "Checked": "#A7CDD0",
    "Oracle": "#5B79A4",
}
SOURCE_CONDITIONS = {"None": "none", "Stale": "stale", "Checked": "checked", "Oracle": "repaired"}
HATCHES = {"None": "", "Stale": "", "Checked": "//", "Oracle": ""}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true",
                        help="Write a review copy under empirical_figures/preview only")
    args = parser.parse_args()
    output = OUT / "preview" if args.preview else OUT
    raw = SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA256, "Diagnostic source changed"
    data = json.loads(raw)
    groups = [("all", "总体", "All questions"), ("harm", "总体", "At risk")]
    expected_counts = {("all", "总体"): 21347, ("harm", "总体"): 3398,
                       ("harm", "静默类"): 1259}
    for (subset, group), expected in expected_counts.items():
        assert data[subset][group]["n"] == expected
    try:
        findfont("Arial", fallback_to_default=False)
        font = "Arial"
    except ValueError:
        font = "DejaVu Sans"
    mpl.rcParams.update({
        "font.family": font, "font.size": 7, "axes.labelsize": 7.2,
        "axes.titlesize": 7.3, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.65, "axes.axisbelow": True,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "empirical-memory-effects", "hatch.linewidth": 0.5,
    })
    fig, axes = plt.subplots(1, 2, figsize=(85 / 25.4, 2.02), sharey=True)
    fig.subplots_adjust(left=0.145, right=0.995, bottom=0.20, top=0.82, wspace=0.36)
    source_rows = []
    paired = []

    def bar(ax, panel, subset, group, label, condition, position, width):
        row = data[subset][group]
        estimate, lo, hi = [100 * v for v in row["acc_" + SOURCE_CONDITIONS[condition]]]
        assert 0 <= lo <= estimate <= hi <= 100
        source_rows.append({
            "panel": panel, "subset": subset, "group": label, "pairs": row["n"],
            "operators": row["operators"], "condition": condition,
            "ex_percent": estimate, "ci95_low": lo, "ci95_high": hi,
        })
        ax.bar(position, estimate, width=width, color=COLORS[condition],
               hatch=HATCHES[condition], edgecolor="#34414C", linewidth=0.45)
        ax.errorbar(position, estimate, yerr=[[estimate - lo], [hi - estimate]],
                    fmt="none", color="#253440", elinewidth=0.65, capsize=2, capthick=0.65)
        ax.text(position, hi + 1.1, f"{estimate:.1f}", ha="center", va="bottom", fontsize=6.8)

    width = 0.32
    for x, (subset, group, label) in enumerate(groups):
        for i, condition in enumerate(("None", "Stale")):
            bar(axes[0], "a", subset, group, label, condition, x + (i - 0.5) * width, width)
        estimate, lo, hi = [100 * v for v in data[subset][group]["stale-none"]]
        paired.append({"group": label, "contrast": "Stale minus None",
                       "difference_pp": estimate, "ci95_low": lo, "ci95_high": hi})
    axes[0].set_xticks(np.arange(len(groups)), [label for _, _, label in groups])
    axes[0].set_xlim(-0.60, 1.60)
    axes[0].set_title("(a) Memory effects", loc="left", fontweight="bold", pad=8)
    axes[0].legend([Patch(facecolor=COLORS[c], edgecolor="#34414C", linewidth=0.45)
                    for c in ("None", "Stale")], ["None", "Stale"],
                   loc="upper right", ncol=1, fontsize=6.3, handlelength=1.0,
                   labelspacing=0.35, borderaxespad=0.25)

    conditions = ("Stale", "Checked", "Oracle")
    for x, condition in enumerate(conditions):
        bar(axes[1], "b", "harm", "静默类", "Silent-change risk subset", condition, x, 0.54)
    axes[1].set_xticks(np.arange(len(conditions)), conditions)
    axes[1].set_xlim(-0.65, 2.65)
    axes[1].set_title("(b) Silent changes", loc="left", fontweight="bold", pad=8)

    for ax in axes:
        ax.set_ylim(0, 60)
        ax.set_yticks([0, 20, 40, 60])
        ax.tick_params(axis="x", length=0, pad=5)
        ax.tick_params(axis="y", width=0.6, length=2.5)
        ax.grid(axis="y", color="#E4E7EB", linewidth=0.5)
    axes[0].set_ylabel("Execution accuracy (%)")
    assert len(source_rows) == 7
    assert [len(ax.patches) for ax in axes] == [4, 3]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_box = axes[0].get_legend().get_window_extent(renderer)
    for label in axes[0].texts:
        assert not label.get_window_extent(renderer).overlaps(legend_box), label.get_text()
    for artist in fig.findobj(mpl.text.Text):
        if artist.get_visible() and artist.get_text().strip():
            box = artist.get_window_extent(renderer)
            assert box.x0 >= -1 and box.y0 >= -1 and box.x1 <= fig.bbox.width + 1 and box.y1 <= fig.bbox.height + 1, artist.get_text()

    output.mkdir(parents=True, exist_ok=True)
    stem = output / "memory_effects"
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(stem.with_suffix(".png"), dpi=320, facecolor="white")
    assert list(ET.parse(stem.with_suffix(".svg")).iter("{http://www.w3.org/2000/svg}text"))
    assert b"/FontFile2" in stem.with_suffix(".pdf").read_bytes()
    plt.close(fig)
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_rows[0]))
        writer.writeheader()
        writer.writerows(source_rows)
    metadata = {
        "source": str(SOURCE.relative_to(ROOT)), "source_sha256": SOURCE_SHA256,
        "dataset": "original frozen BIRD Dev single-step diagnostic",
        "model": "Qwen3.8-27B", "generator": "DAIL-SQL first pass",
        "center": "pool pairs within each operator, then weight operators equally",
        "interval": "archived 95% percentile bootstrap interval, events resampled within operator",
        "bootstrap_draws": 2000, "bootstrap_seed": 0,
        "counts": "event-question pairs; displayed subsets overlap",
        "at_risk_exposure": "pre-budget selected historical examples",
        "paired_stale_none": paired, "font": font,
        "colors": COLORS,
        "status": "preview_not_integrated" if args.preview else "rendered",
        "archetype": "quantitative grid",
        "claim": "Aggregate gains from historical memory coexist with local harm; compilation filtering does not recover silent-change errors, while updated reference memory provides recovery potential.",
        "figure_width_mm": 85, "figure_height_inches": 2.02,
        "layout": "single-column figure with two side-by-side panels",
        "panel_bar_counts": {"a": 4, "b": 3},
        "sample_counts_in_caption": {"all_evaluation": 21347, "at_risk": 3398,
                                     "silent_change_at_risk": 1259},
        "new_model_calls": 0, "new_bootstrap_draws": 0,
        "qa": {"labels_inside_canvas": True, "labels_clear_of_legend": True,
               "editable_svg_text": True, "embedded_pdf_font": True},
    }
    stem.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    caption = (
        "Historical memory in the frozen BIRD Dev single-step diagnostic with Qwen3.8-27B and DAIL-SQL. "
        "(a) None and Stale on all evaluation pairs (n = 21,347) and at-risk pairs (n = 3,398). "
        "(b) Stale, Checked, and Oracle on silent-change at-risk pairs (n = 1,259). "
        "Bars show EX averaged equally across operators; whiskers are archived 95% percentile intervals "
        "from 2,000 within-operator event bootstrap draws (seed 0). "
        "Counts are event-question pairs, and subsets overlap. "
        "At-risk membership uses pre-budget retrieval. Complete estimates appear in Appendix B."
    )
    stem.with_name("memory_effects_caption.txt").write_text(caption + "\n", encoding="utf-8")
    print("Rendered seven bars, archived intervals, source CSV, and a draft caption.")
    print("Preview only; manuscript assets and compiled paper unchanged." if args.preview else "Updated figure assets.")


if __name__ == "__main__":
    main()
