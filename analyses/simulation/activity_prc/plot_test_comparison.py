#!/usr/bin/env python
"""Test comparison for the manuscript: auROC and auPRC across the three regimes,
and auPRC alone for the Brief Communication.

Datasets on x with the tests side by side within each, since the comparison
the panel supports is between tests within one regime.

Replaces the barcharts previously produced by all_prc_summary.ipynb. Two
changes of substance:

  - Box plots rather than bars. Each point estimate rests on 25 simulated
    experiments (5 ground-truth draws x 5 replicates), and the spread is the
    result: the Wald test's mean is unremarkable on Zhao et al. while its
    replicate spread is five times any other test's. A bar hides that.
  - No pooled column. auROC is not comparable across regimes of different
    difficulty, so a median over all three answers no question. Pooling is
    also actively misleading here: the two tests that cannot be run on Yin
    et al. would be scored only on the two easier datasets and would top the
    ranking (Wald 0.899 pooled against 0.878 for the t-test, which reverses
    on the datasets where both ran).

Two cells are deliberately absent rather than plotted:

  Yin et al. x Wald       Wald is the only test that reads the fitted model
                          rather than the counts, and those orthos were fit
                          under plain consider-missing rather than with the
                          MOI correction that dataset's canonical fit uses
                          (design fit_mode='cm_phantom'). The coefficients and
                          their standard errors therefore both omit the
                          transfection term, and the number is not comparable
                          to the other two regimes.
  Yin et al. x pseudobulk Pseudobulk collapses cells to one mean per replicate
                          and needs at least two per group. This design has one
                          biological replicate.

Reads the cached per-replicate summaries, so it needs no cluster and no dask.

    python analyses/simulation/activity_prc/plot_test_comparison.py
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["svg.fonttype"] = "none"

BASE = pathlib.Path(__file__).resolve().parent
OUT = BASE / "output" / "paper_figs"

MUTED = "#6b6b6b"
INK = "#1a1a1a"

DATASETS = [("shendure", "Lalanne et al."),
            ("cohen", "Zhao et al."),
            ("seelig", "Yin et al.")]
TEST_LABEL = {"mwu": "MWU", "ttest": "t-test", "ks": "KS",
              "pseudobulk": "pseudobulk", "wald_auto": "Wald"}
TEST_ORDER = ["mwu", "ttest", "ks", "pseudobulk", "wald_auto"]
# Panel A's test colours (plot_curves.py, where the palette is validated), so
# a hue names the same test throughout the figure.
TEST_COLOR = {"mwu": "#0072b2", "ttest": "#d55e00", "ks": "#1ca271",
              "pseudobulk": "#5d06ca", "wald_auto": "#90026f"}

# (dataset, test) pairs that are not evaluable; see module docstring.
EXCLUDED = {("seelig", "wald_auto"), ("seelig", "pseudobulk")}
# The cell-type-specificity benchmark (ct_specificity.py, with Wald from
# ct_specificity_wald.py) has the same gaps as activity.
EXCLUDED_CTSPEC = EXCLUDED


def load(hypothesis="activity", excluded=EXCLUDED):
    frames = []
    for ds, _ in DATASETS:
        f = BASE / ds / "output" / f"{ds}_5x5_{hypothesis}_summary.tsv"
        assert f.is_file(), f"missing summary: {f}"
        d = pd.read_csv(f, sep="\t")
        d["dataset"] = ds
        frames.append(d)
    a = pd.concat(frames, ignore_index=True)
    # Without a reporter the count tests are stored as "<test>_deflated"; they
    # are the same test, so they share a slot and a colour.
    a["test"] = a["test"].str.removesuffix("_deflated")

    for col in ("auroc", "auprc", "test", "replicate", "gt_draw"):
        assert col in a.columns, f"summary is missing {col}"

    # Drop the pairs we cannot evaluate before anything is summarised, so an
    # excluded cell cannot leak into the aggregate.
    before = len(a)
    a = a[~a.set_index(["dataset", "test"]).index.isin(excluded)].copy()
    print(f"dropped {before - len(a)} rows for excluded (dataset, test) pairs")

    # Every surviving cell should rest on the full 5x5 design.
    n = a.groupby(["dataset", "test"]).size()
    assert (n >= 20).all(), f"thin cells: {n[n < 20].to_dict()}"
    return a


def panel(ax, a, metric, excluded=EXCLUDED):
    """One metric: datasets on x, a box per test within each.

    Tests keep a fixed slot in every group, so a test the design cannot run
    leaves a gap rather than shifting its neighbours.
    """
    width = 0.8 / len(TEST_ORDER)

    for di, (ds, _lab) in enumerate(DATASETS):
        for ti, test in enumerate(TEST_ORDER):
            sub = a[(a.test == test) & (a.dataset == ds)]
            if sub.empty:
                assert (ds, test) in excluded, f"no rows for ({ds}, {test})"
                continue
            c = TEST_COLOR[test]
            pos = di + (ti - (len(TEST_ORDER) - 1) / 2) * width
            ax.boxplot([sub[metric].values], positions=[pos], widths=width * 0.85,
                       patch_artist=True, showfliers=False, zorder=3,
                       medianprops=dict(color=INK, lw=1.1),
                       whiskerprops=dict(color=c, lw=0.9),
                       capprops=dict(color=c, lw=0.9),
                       boxprops=dict(facecolor=c, edgecolor=c, alpha=0.55, lw=0.9))

    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([lab for _, lab in DATASETS], fontsize=7)
    ax.set_xlim(-0.5, len(DATASETS) - 0.5)
    ax.set_ylabel(f"au{metric[2:].upper()}", fontsize=8, color=INK)
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=7, length=0)


def facets(a, metric, figsize):
    """One metric as one small panel per dataset, tests named down the shared
    y axis, boxes gray and MWU in ink.

    For a figure whose other panels already spend the paper's blue, vermillion
    and green on other meanings: five more test hues cannot be told apart from
    those (validated), so this names the tests instead of keying them by hue,
    and needs no legend. The x axis is shared so the regimes stay comparable.
    """
    fig, axes = plt.subplots(1, len(DATASETS), figsize=figsize, sharex=True,
                             sharey=True)
    rows = {t: len(TEST_ORDER) - 1 - i for i, t in enumerate(TEST_ORDER)}  # MWU on top
    for ax, (ds, lab) in zip(axes, DATASETS):
        for test in TEST_ORDER:
            sub = a[(a.test == test) & (a.dataset == ds)]
            if sub.empty:
                assert (ds, test) in EXCLUDED, f"no rows for ({ds}, {test})"
                continue
            c = INK if test == "mwu" else FACET_GRAY
            ax.boxplot([sub[metric].values], positions=[rows[test]], orientation="horizontal",
                       widths=0.6, patch_artist=True, showfliers=False, zorder=3,
                       # white on the ink MWU box, where an ink median vanishes
                       medianprops=dict(color="#ffffff" if test == "mwu" else INK, lw=1.1),
                       whiskerprops=dict(color=c, lw=0.9),
                       capprops=dict(color=c, lw=0.9),
                       boxprops=dict(facecolor=c, edgecolor=c, lw=0.9))
        ax.set_title(lab, fontsize=7, color=INK)
        ax.grid(True, axis="x", color="#e6e6e6", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#cccccc")
        ax.tick_params(colors=MUTED, labelsize=7, length=0)
    axes[0].set_yticks([rows[t] for t in TEST_ORDER])
    axes[0].set_yticklabels([TEST_LABEL[t] for t in TEST_ORDER], fontsize=7)
    axes[0].set_ylim(-0.6, len(TEST_ORDER) - 0.4)
    # on the middle facet: fig.supxlabel leaves a gap under tight_layout
    axes[len(axes) // 2].set_xlabel(f"au{metric[2:].upper()}", fontsize=8, color=INK)
    return fig


# name -> (metrics, figsize in inches, layout). The figsize is the width each
# is included at in the manuscript, so its 7/8pt type prints at 7/8pt.
#   test_comparison_box    both metrics, full text width, tests keyed by hue
#                          (Extended Data)
#   test_comparison_auprc  auPRC alone, one facet per dataset, tests named on
#                          the axis, beside one volcano in the Brief
#                          Communication's Fig. 2 (0.64 text width)
FIGURES = {"test_comparison_box": (["auroc", "auprc"], (6.55, 2.6), "hue"),
           "test_comparison_auprc": (["auprc"], (4.4, 2.6), "facets")}
# Extended Data: auROC for both hypotheses in Fig. 2A's facet style, one row
# per hypothesis. auPRC is left to Fig. 2A, and is not comparable across the
# two rows anyway: a random test scores the prevalence, 0.30 for activity and
# 0.51 for cell-type specificity, whereas auROC scores 0.5 for both.
GRID_FIGURE = ("test_comparison_auroc_grid", (6.55, 2.7))
FACET_GRAY = "#cdcdcd"   # light enough that the ink MWU box stands out at print size


def facet_grid(rows, metric, figsize):
    """rows: [(row label, frame, excluded pairs)]. Facets as in facets(), one
    row per hypothesis, with a single x range across every facet so a box
    reads the same in either row."""
    fig, axes = plt.subplots(len(rows), len(DATASETS), figsize=figsize,
                             sharex=True, sharey=True, squeeze=False)
    slot = {t: len(TEST_ORDER) - 1 - i for i, t in enumerate(TEST_ORDER)}  # MWU on top
    for r, (row_label, a, excluded) in enumerate(rows):
        for ax, (ds, lab) in zip(axes[r], DATASETS):
            for test in TEST_ORDER:
                sub = a[(a.test == test) & (a.dataset == ds)]
                if sub.empty:
                    assert (ds, test) in excluded, f"{row_label}: no rows for ({ds}, {test})"
                    continue
                c = INK if test == "mwu" else FACET_GRAY
                ax.boxplot([sub[metric].values], positions=[slot[test]],
                           orientation="horizontal", widths=0.6, patch_artist=True,
                           showfliers=False, zorder=3,
                           medianprops=dict(color="#ffffff" if test == "mwu" else INK, lw=1.1),
                           whiskerprops=dict(color=c, lw=0.9),
                           capprops=dict(color=c, lw=0.9),
                           boxprops=dict(facecolor=c, edgecolor=c, lw=0.9))
            if r == 0:
                ax.set_title(lab, fontsize=7, color=INK)
            ax.grid(True, axis="x", color="#e6e6e6", lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#cccccc")
            ax.tick_params(colors=MUTED, labelsize=7, length=0)
        axes[r][0].set_ylabel(row_label, fontsize=8, color=INK, labelpad=6)
    axes[0][0].set_yticks([slot[t] for t in TEST_ORDER])
    axes[0][0].set_yticklabels([TEST_LABEL[t] for t in TEST_ORDER], fontsize=7)
    axes[0][0].set_ylim(-0.6, len(TEST_ORDER) - 0.4)
    axes[-1][len(DATASETS) // 2].set_xlabel(f"au{metric[2:].upper()}", fontsize=8, color=INK)
    return fig


def draw(a, name, metrics, figsize, layout, excluded=EXCLUDED):
    if layout == "facets":
        assert len(metrics) == 1, "facets draws one metric"
        save(facets(a, metrics[0], figsize), name, rect=(0, 0, 1, 1))
        return
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize, squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        panel(ax, a, metric, excluded)

    # Key only the tests drawn: a test excluded everywhere has no box to name.
    shown = [t for t in TEST_ORDER if t in set(a["test"])]
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=TEST_COLOR[t],
                             edgecolor=TEST_COLOR[t], alpha=0.55)
               for t in shown]
    fig.legend(handles=handles,
               labels=[TEST_LABEL[t] for t in shown],
               loc="lower center", ncol=len(shown), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.0))

    save(fig, name, rect=(0, 0.08, 1, 1))


def save(fig, name, rect):
    fig.tight_layout(rect=rect)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT/(name + '.svg')} and .png")


def main():
    a = load()
    for name, (metrics, figsize, layout) in FIGURES.items():
        draw(a, name, metrics, figsize, layout)

    c = load("ctspec", EXCLUDED_CTSPEC)
    name, figsize = GRID_FIGURE
    save(facet_grid([("activity", a, EXCLUDED),
                     ("cell-type specificity", c, EXCLUDED_CTSPEC)],
                    "auroc", figsize), name, rect=(0, 0, 1, 1))

    for label, d in (("activity", a), ("cell-type specificity", c)):
        for metric in ("auroc", "auprc"):
            print(f"\n{label}: median {metric} by dataset:")
            med = d.groupby(["dataset", "test"])[metric].median().unstack()
            print(med.reindex(columns=TEST_ORDER).round(3).to_string())


if __name__ == "__main__":
    main()
