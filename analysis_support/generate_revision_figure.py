"""Generate Figure 4: matched robustness, decision curve, and shift stress test.

Figure contract
---------------
Core conclusion: availability masks provide a small, pipeline-dependent internal
increment that disappears with native NaN routing and reverses under synthetic
test-time documentation loss.
Archetype: quantitative grid.
Evidence map: (a) imputer/learner dependence; (b) bounded exploratory clinical
relevance; (c) documentation-shift failure mode.
Statistics: descriptive means over 25 overlapping outer splits; no confidence
interval or hypothesis test. Decision curves use encounter-level probabilities
averaged across five repeated out-of-fold predictions.
Output: 183-mm double-column figure; editable SVG/PDF plus 600-dpi TIFF/PNG.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs" / "tables" / "route_a_major_revision_experiments.json"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREY = "#777777"
LIGHT_GREY = "#D9D9D9"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 6.2,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def panel_label(ax, label: str) -> None:
    ax.text(-0.18, 1.07, label, transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, bbox_inches="tight")


def main() -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    logistic = {row["imputer"]: row for row in data["logistic_imputation"]["paired_summary"]}
    tree = {row["missingness_method"]: row for row in data["tree_model"]["paired_summary"]}

    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.55), gridspec_kw={"width_ratios": [1.05, 1.15, 1.0]})

    # a: pipeline dependence
    ax = axes[0]
    labels = ["Median +\nmultinomial", "KNN-5 +\nmultinomial", "Iterative +\nmultinomial",
              "Median +\nboosting", "Native NaN +\nboosting"]
    values = [logistic["median"]["delta_qwk_mean"], logistic["knn5"]["delta_qwk_mean"],
              logistic["iterative"]["delta_qwk_mean"], tree["median"]["delta_qwk_mean"],
              tree["native_nan"]["delta_qwk_mean"]]
    x = np.arange(len(values))
    colours = [VERMILLION, VERMILLION, VERMILLION, "#E69F00", GREY]
    bars = ax.bar(x, values, color=colours, edgecolor="black", linewidth=0.45, width=0.68)
    bars[-1].set_hatch("///")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(x, labels, rotation=37, ha="right")
    ax.set_ylabel(r"$\Delta$QWK (augmented $-$ value-only)")
    ax.set_ylim(-0.004, 0.0315)
    ax.set_title("Representation benefit attenuates")
    for xi, value in zip(x, values):
        ax.text(xi, value + 0.0014, f"{value:+.3f}", ha="center", va="bottom", fontsize=6.2)
    panel_label(ax, "a")

    # b: decision curves
    ax = axes[1]
    dca = data["clinical_utility"]["decision_curve"]
    threshold = np.array([row["threshold"] for row in dca["base"]])
    base_nb = np.array([row["net_benefit"] for row in dca["base"]])
    flags_nb = np.array([row["net_benefit"] for row in dca["flags"]])
    all_nb = np.array([row["net_benefit"] for row in dca["treat_all"]])
    ax.plot(threshold, base_nb, color=BLUE, marker="o", markersize=3, linewidth=1.3, label="Value-only")
    ax.plot(threshold, flags_nb, color=VERMILLION, marker="s", markersize=3, linewidth=1.3, label="Augmented")
    ax.plot(threshold, all_nb, color=GREY, linestyle="--", linewidth=1.0, label="Treat all")
    ax.axhline(0, color="black", linestyle=":", linewidth=0.9, label="Treat none")
    ax.set_xlim(0.095, 0.605)
    ax.set_ylim(-0.02, 0.32)
    ax.set_xlabel("Action threshold")
    ax.set_ylabel("Net benefit")
    ax.set_title("Exploratory decision curve")
    ax.legend(loc="upper right", handlelength=2.0, labelspacing=0.25)
    panel_label(ax, "b")

    # c: synthetic documentation loss
    ax = axes[2]
    rates = np.array([0, 5, 10, 20])
    shift = {int(round(row["shift_rate"] * 100)): row for row in data["documentation_shift"]["paired_summary"]}
    base = np.array([logistic["median"]["base_qwk_mean"], shift[5]["base_qwk_mean"],
                     shift[10]["base_qwk_mean"], shift[20]["base_qwk_mean"]])
    flags = np.array([logistic["median"]["flags_qwk_mean"], shift[5]["flags_qwk_mean"],
                      shift[10]["flags_qwk_mean"], shift[20]["flags_qwk_mean"]])
    ax.plot(rates, base, color=BLUE, marker="o", markersize=4, linewidth=1.5, label="Value-only")
    ax.plot(rates, flags, color=VERMILLION, marker="s", markersize=4, linewidth=1.5, label="Augmented")
    ax.fill_between(rates, base, flags, color=LIGHT_GREY, alpha=0.55, zorder=0)
    ax.set_xticks(rates)
    ax.set_xlabel("Additional test-cell masking (%)")
    ax.set_ylabel("Mean QWK")
    ax.set_ylim(0.20, 0.52)
    ax.set_title("Documentation shift reverses benefit")
    ax.legend(loc="lower left", handlelength=2.0, labelspacing=0.25)
    panel_label(ax, "c")

    for ax in axes:
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.55, zorder=-2)
        ax.tick_params(length=2.5, width=0.7)

    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.30, top=0.86, wspace=0.42)
    save(fig, "figure_4_extended_robustness")
    plt.close(fig)


if __name__ == "__main__":
    main()
