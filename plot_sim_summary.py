"""plot_sim_summary.py -- the simulations side by side, one figure per paper analysis.

Reads the tables the paper's plot stages write per tag (results/simulations/<tag>/...; tag `real`: results/).
One column per tag, one row per measure, y shared along a row so a null is read on the planted scale; every row is
the paper figure's per-region mean +/- SEM over subjects with FDR stars (fc.roi_dot_panel).
  fig2_response   Δ word (A), latency (B)
  fig3_variance   variance shares of power and latency (no stars: shares, not tests)
  fig4_timing     within-region lag (A), lag split by occipital latency (B); connectivity vs latency difference (C)
  fig5_previous   long - short ISI (B); late ISI and previous word, partial r (C); the previous word's delay
  fig6_recall     recall model per SD of the region's state (A), reliability (B)
-> figures/simulations/composite/<figure>.png

    python plot_sim_summary.py [--tags hg_null sync_equal hg_latency strong] [--results results.smokescreen]
"""
from __future__ import annotations

import argparse
import os
from os.path import exists, join

import matplotlib.pyplot as plt
import pandas as pd

import fc_comparison_functions as fc

RESULTS = "results"   # --results: e.g. results.smokescreen
TITLES = {"hg_null": "Null", "sync_equal": "Equal (long-tailed)", "hg_latency": "Latency plant",
          "strong": "Power plant (frontal)", "real": "Real"}


def read(tag: str, path: str) -> pd.DataFrame | None:
    full_path = join(RESULTS if tag == "real" else join(RESULTS, "simulations", tag), path)
    return pd.read_csv(full_path) if exists(full_path) else None


def as_stats(df: pd.DataFrame, lobe: str, mean: str, sem: str | None = None, q: str | None = None) -> pd.DataFrame:
    """Any per-lobe table -> the roi_stats columns roi_dot_panel reads (sem / q missing: none drawn)."""
    return pd.DataFrame({"roi": "B-" + df[lobe], "mean": df[mean], "sem": df[sem] if sem else 0.0,
                         "q": df[q] if q else float("nan")})


def dots(*measures: tuple[str, str]):
    """Panel: roi_dot_panel over {x label: stats table at that path} (tables with roi/mean/sem/q)."""
    def panel(ax, tag) -> bool:
        tables = {label: t for label, path in measures if (t := read(tag, path)) is not None}
        if tables:
            fc.roi_dot_panel(ax, tables, "")
        return bool(tables)
    return panel


def latency(ax, tag) -> bool:
    """Fig. 2B: electrode latency, averaged per subject and region (no test against 0)."""
    lat = read(tag, "timing/electrode_latency.csv")
    if lat is None:
        return False
    per_subject = lat.assign(sub=lat["el"].str.split("|").str[0], roi="B-" + lat["lobe"]).groupby(["sub", "roi"], as_index=False)["lat"].mean()
    fc.roi_dot_panel(ax, {"Latency": fc.roi_stats(per_subject, "lat").assign(q=float("nan"))}, "")
    return True


def shares(band: str):
    """Fig. 3: each variance group's share per region (plot_variance_structure.GROUPS)."""
    from plot_variance_structure import GROUPS
    def panel(ax, tag) -> bool:
        comps = read(tag, "variance_structure/components.csv")
        if comps is None:
            return False
        comps = comps[comps["band"] == band].assign(share=lambda d: d["var"] / d.groupby("lobe")["var"].transform("sum"))
        fc.roi_dot_panel(ax, {group.split(" (")[0]: as_stats(comps[comps["term"].isin(terms)].groupby("lobe", as_index=False)["share"].sum(),
                                                             "lobe", "share")
                              for group, (terms, _) in GROUPS.items()}, "")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
        return True
    return panel


def connectivity(ax, tag) -> bool:
    """Fig. 4B: connectivity per latency-difference bin, slope per 100 ms in the title."""
    conn = read(tag, "timing/connectivity_stats.csv")
    if conn is None:
        return False
    ax.errorbar(conn["bin"], conn["mean"], yerr=conn["sem"], fmt="o-", color="k", ms=4)
    ax.axhline(0, color="0.5", lw=0.8); ax.set_xlabel("Latency difference (ms)")
    ax.set_title(f"slope {conn['per_100ms_mean'].iloc[0]:+.4f} / 100 ms, p = {conn['per_100ms_p'].iloc[0]:.2g}")
    return True


def recall(measure: str):
    """Fig. 6A: one predictor's coefficient per SD of the region's state (power, latency, previous event, ISI)."""
    def panel(ax, tag) -> bool:
        model = read(tag, "recall/recall_model_stats.csv")
        if model is None:
            return False
        rows = model[(model["term"] == measure) & (model["model"] == "brain")]
        fc.roi_dot_panel(ax, {"": as_stats(rows, "lobe", "est_corrected", "se_corrected", "q")}, "")
        return True
    return panel


def reliability(ax, tag) -> bool:
    """Fig. 6B: split-half reliability stepped up to the region."""
    rel = read(tag, "recall/recall_reliability.csv")
    if rel is None:
        return False
    fc.roi_dot_panel(ax, {label: as_stats(rel[rel["measure"] == m], "lobe", "rel", "rel_sem")
                         for m, label in (("event_power", "Power"), ("latency", "Latency"))}, "")
    return True


T = "timing/{}_stats.csv"
# {figure: [(y label, panel)] one row each}
ANALYSES = {
    "fig2_response": [("High gamma Δ word\n(Cohen's d)", dots(("Δ word", "burke_roi_power/roi_power_word_on_high_gamma_stats.csv"))),
              ("Latency (ms)", latency)],
    "fig3_variance": [("Share of power", shares("high_gamma")), ("Share of latency", shares("latency"))],
    "fig4_timing": [("Lag, late − early (ms)", dots(("Within region", T.format("held_out_lag")), ("By occipital", T.format("propagation_shift")))),
               ("Event-by-event\nconnectivity", connectivity)],
    "fig5_previous": [("Long − short ISI\n(power, Cohen's d units)", dots(("Power", T.format("isi_power")))),
                 ("Long − short ISI (ms)", dots(("Latency", T.format("isi_lat")))),
                 *[(f"Partial r with\nthe {name}", dots(("Late ISI", f"recall/state_isi_{m}_stats.csv"), ("Previous event", f"recall/state_prev_{m}_stats.csv")))
                   for m, name in (("event_power", "power"), ("latency", "latency"))],
                 ("Previous word's delay (ms)", dots(("Lag", T.format("prev_lat"))))],
    "fig6_recall": [("Log-odds per SD\n(power)", recall("event_power")), ("Log-odds per SD\n(latency)", recall("latency")),
               ("Reliability", reliability)]}


def main() -> None:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tags", nargs="+", default=list(TITLES)[:-1])
    parser.add_argument("--out-dir", default=join("figures", "simulations", "composite"))
    parser.add_argument("--results", default=RESULTS, help="tables root (results.smokescreen: the test run)")
    args = parser.parse_args()
    RESULTS = args.results
    os.makedirs(args.out_dir, exist_ok=True)
    for name, rows in ANALYSES.items():
        fig, axes = plt.subplots(len(rows), len(args.tags), figsize=(4.5 * len(args.tags), 3.2 * len(rows)),
                                 sharey="row", squeeze=False, layout="constrained")
        for i, (ylabel, panel) in enumerate(rows):
            for ax, tag in zip(axes[i], args.tags):
                if not panel(ax, tag):
                    ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", color="0.5")
                if i == 0:
                    ax.set_title(TITLES.get(tag, tag) + (f"\n{ax.get_title()}" if ax.get_title() else ""))
                if ax.get_legend():
                    ax.get_legend().remove()   # one lobe legend, below the figure
            axes[i, 0].set_ylabel(ylabel)
        handles = {h.get_label(): h for ax in axes.ravel() for h in ax.get_legend_handles_labels()[0]}
        if handles:   # none while a figure's stage has not run
            fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=len(handles), frameon=False)
        fc.legible(fig, 6.5)
        out_stem = join(args.out_dir, name)
        fig.savefig(f"{out_stem}.png")
        plt.close(fig)
        print(f"[saved] {out_stem}.png")


if __name__ == "__main__":
    main()
