"""fc_comparison_functions.py — shared helpers: per-session clip loading (load_prepost), session
lists and the parallel compute runner, region mapping, per-region statistics and figure panels.

Third-party stubs are weak, so the unknown-type pyright rules are narrowed to
warnings; the other strict-mode rules stay on.
"""
# pyright: reportUnknownMemberType=warning, reportUnknownArgumentType=warning, reportUnknownVariableType=warning, reportAttributeAccessIssue=warning, reportConstantRedefinition=warning
from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

import numpy as np
from scipy.stats import ttest_1samp  # pyright: ignore[reportMissingTypeStubs]
from scipy.stats import t as tdist  # pyright: ignore[reportMissingTypeStubs]
from statsmodels.stats.multitest import multipletests  # pyright: ignore[reportMissingTypeStubs]

import functools
import os
from os.path import join

import pandas as pd

import matplotlib.pyplot as plt
plt.style.use(os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper.mplstyle"))   # every figure

from misc import *  # noqa: F401,F403

from project_paths import (
    SCRATCH_DIR as _SCRATCH_DIR,
    BANDS as bands, MT_BANDWIDTH, REAL_DATA_BUFFER_MS,  # noqa: F401 (compute.py reads them as fc.*)
    get_default,
)

root_dir: str = str(_SCRATCH_DIR)

import helper
from helper import *  # noqa: F401,F403  # pyright: ignore[reportAssignmentType]
helper.root_dir = root_dir

from pathlib import Path
import pickle

def load_pickle(path: str) -> Any:
    """pickle.load. A session result's `reg_full` is refreshed from the session's
    CURRENT pairs table, so atlas fixes apply without recomputing."""
    with open(path, "rb") as f:
        result = pickle.load(f)
    if isinstance(result, dict) and "sid" in result and "reg_full" in result:
        regions = session_regions(*map(str, result["sid"][:3]))
        if regions is not None and len(regions) == len(result["reg_full"]):
            result["reg_full"] = regions
    return result


@functools.lru_cache(maxsize=None)
def session_regions(sub: str, exp: str, sess: str) -> NDArrayAny | None:
    """Region label per pair from the session's pairs table (None if absent).
    Depth pairs with no volumetric atlas label get the whole-brain label the RAM imaging
    pipeline dropped (recover_labels, Riley's label database at <root_dir>/IMAGING_LABEL_DB;
    white matter / ventricles stay unlabelled); pairs the database lacks get a neighbour
    label (mni_neighbour_labels)."""
    import recover_labels as rl
    pairs = helper.get_pairs(get_dfrow((sub, exp, sess)))
    if pairs is None:
        return None
    unlabelled_depth = (pairs["type_1"].isin(["D", "UD"]).to_numpy()
                        & (helper.get_atlas_labels_by_type(pairs)["atlas"].astype(str) == "no atlas").to_numpy())
    rl.DB = join(root_dir, IMAGING_LABEL_DB)
    pair_wb, contact_wb = rl.load_pair_wb(sub), rl.load_contact_wb(sub)
    recovered = np.array([rl.recover_pair_label(lab, pair_wb, contact_wb)[0] if needs_label else None
                          for lab, needs_label in zip(pairs["label"], unlabelled_depth)], dtype=object)
    found = recovered != None   # noqa: E711
    if found.any():
        pairs = pairs.copy()
        pairs.loc[found, "wb.region"] = recovered[found]
    regions = np.array(helper.regionalize_electrodes_by_type(pairs), dtype=object)   # writable copy
    still_unlabelled = unlabelled_depth & ~found
    if still_unlabelled.any():
        regions[still_unlabelled] = mni_neighbour_labels(
            sub, pairs.loc[still_unlabelled, ["mni.x", "mni.y", "mni.z"]].to_numpy(float))
    return regions


IMAGING_LABEL_DB = "imaging_label_recovery"   # copied from /Volumes/penn/cml_imaging_label_recovery_2026-10-21
MNI_LABEL_RADIUS_MM, MNI_LABEL_MIN_NEIGHBOURS = 5.0, 3


@functools.lru_cache(maxsize=1)
def _depth_label_reference() -> tuple[Any, NDArrayAny, NDArrayAny]:
    """(KD-tree of MNI coords, region label, subject) for every depth pair with a
    stein/das/wb label, over all sessions' pairs tables (one row per subject x pair)."""
    from glob import glob
    from scipy.spatial import cKDTree
    rows = []
    for path in glob(join(root_dir, "electrode_information", "pairs", "*_pairs.json")):
        sub = os.path.basename(path).rsplit("_", 3)[0]
        pairs = pd.read_json(path).fillna("nan")
        labelled_depth = (pairs["type_1"].isin(["D", "UD"]).to_numpy()
                          & helper.get_atlas_labels_by_type(pairs)["atlas"].isin(["stein.region", "das.region", "wb.region"]).to_numpy())
        regions = np.asarray(helper.regionalize_electrodes_by_type(pairs), dtype=object)
        for i in np.flatnonzero(labelled_depth):
            if isinstance(regions[i], str):
                rows.append((sub, pairs["label"].iloc[i], regions[i], *pairs[["mni.x", "mni.y", "mni.z"]].iloc[i]))
    reference = pd.DataFrame(rows, columns=["sub", "label", "region", "x", "y", "z"]).drop_duplicates(["sub", "label"])
    reference = reference[np.isfinite(reference[["x", "y", "z"]].astype(float)).all(axis=1)]
    return (cKDTree(reference[["x", "y", "z"]].to_numpy(float)), reference["region"].to_numpy(object),
            reference["sub"].to_numpy(object))


def mni_neighbour_labels(sub: str, xyz: NDArrayAny) -> NDArrayAny:
    """Region of each MNI point: majority label of expert/atlas-labelled depth pairs
    of OTHER subjects within MNI_LABEL_RADIUS_MM (>= MNI_LABEL_MIN_NEIGHBOURS), else
    NaN. Leave-one-subject-out on labelled pairs (2026-10-03): 89% 12-ROI / 79%
    fine-region agreement, 70% of pairs covered."""
    from collections import Counter
    tree, region, subs = _depth_label_reference()
    out = np.full(len(xyz), np.nan, dtype=object)
    for i, neighbours in enumerate(tree.query_ball_point(np.nan_to_num(xyz, nan=1e6), MNI_LABEL_RADIUS_MM)):
        other_subject_labels = [region[j] for j in neighbours if subs[j] != sub]
        if len(other_subject_labels) >= MNI_LABEL_MIN_NEIGHBOURS:
            out[i] = Counter(other_subject_labels).most_common(1)[0][0]
    return out


def _assert_time_axis_covers(
    t: NDArrayAny, min_pre: float, max_post: float,
    contrast_label: str, tol: float = 10.0,
) -> None:
    """Raise ValueError if the EEG time axis (ms) does not cover [min_pre, max_post]
    within `tol` ms on either side. `tol` accommodates the slowest native sample
    rate (>= 100 Hz) that could leave the resampled axis short by one native-rate
    sample at either end."""
    if t[0] > min_pre + tol or t[-1] < max_post - tol:
        raise ValueError(
            f"Time axis {t[0]} to {t[-1]} does not cover required "
            f"window of {min_pre} to {max_post} ms for '{contrast_label}' contrast "
            f"(tolerance {tol:.1f} ms)."
        )


def assert_windows_disjoint(
    pre_win: tuple[float, float], post_win: tuple[float, float],
) -> None:
    """Raise ValueError if two (lo, hi) ms analysis windows overlap.

    The word off / word on contrast must compare temporally disjoint real-data
    epochs. Touching at a shared boundary (hi == lo) is allowed.
    """
    (lo1, hi1), (lo2, hi2) = pre_win, post_win
    if not (hi1 <= lo2 or hi2 <= lo1):
        raise ValueError(
            f"analysis windows overlap: pre={pre_win} post={post_win}; "
            "pre/post must be disjoint."
        )


def equalize_time_length(*arrays: NDArrayAny) -> tuple[NDArrayAny, ...]:
    """Truncate the last (time) axis of each array to the common minimum length.

    Resolves an off-by-one (e.g. 150 vs 149 samples from inclusive time
    masks + sub-sample resample grid phase) so the word-off and word-on clips
    carry identical sample counts. Dropped samples are split
    SYMMETRICALLY across both ends (floor(d/2) from the start, the remainder
    from the end) so the kept window stays centred; an odd surplus drops the
    extra sample from the end.
    """
    if not arrays:
        raise ValueError("equalize_time_length requires at least one array")
    n = min(int(a.shape[-1]) for a in arrays)
    if n <= 0:
        raise ValueError(f"empty time axis after equalization (n={n})")
    out: list[NDArrayAny] = []
    for a in arrays:
        drop = int(a.shape[-1]) - n
        left = drop // 2
        out.append(a[..., left:int(a.shape[-1]) - (drop - left)])
    return tuple(out)


def band_analytic(x: NDArrayAny, sf: float, fmin: float, fmax: float) -> NDArrayAny:
    """Band-pass + Hilbert over the whole (buffered) clip, so the filter edge sits
    in the buffer."""
    import mne
    from scipy.signal import hilbert
    from mne.filter import next_fast_len
    filtered = mne.filter.filter_data(np.asarray(x, float), sf, fmin, fmax, verbose=False)
    n = filtered.shape[-1]
    return hilbert(filtered, N=next_fast_len(n), axis=-1)[..., :n]

# Pre/post spec: PRE_WORD events load at the pre window and WORD events at the
# post window (disjoint), each widened by the real-data buffer.
PREPOST_SPEC: dict[str, dict[str, Any]] = {
    "word_on": {"pre_win": (-700.0, -100.0), "post_win": (0.0, 600.0),
                "post_load_win": (0.0, 1000.0)},   # word-on clip: the stored envelopes span 0-1000 ms
}


def load_prepost(dfrow: pd.Series, beh: str, events: pd.DataFrame, real_data_buffer_ms: float,
                 simulation_tag: str | None = None) -> tuple[Any, Any]:
    """(word-off clip, word-on clip) from SEPARATE event-locked loads: the pre-type events
    (events.attrs['mask'] == False) at the pre window, the post-type (mask == True) at post_load_win,
    each widened by a real-data buffer.

    Guards (enforced just before the events are consumed):
      * both POST (mask=True) and PRE (mask=False) groups are present — catches
        stale pre-item-4 event files that lack the PRE_WORD/PRE_REC_WORD copies;
      * PRE and POST share onsets row-for-row (PRE_* are copies of WORD/REC_WORD);
      * each loaded clip's time axis covers its window (catches a clip
        clipped at the recording boundary).
    """
    spec = PREPOST_SPEC[beh]
    pre_win = tuple(spec["pre_win"]); post_load_win = tuple(spec["post_load_win"])
    assert_windows_disjoint(pre_win, tuple(spec["post_win"]))
    full_mask = np.asarray(events.attrs["mask"], dtype=bool)   # True=post, False=pre
    if not full_mask.any() or full_mask.all():
        raise ValueError(
            f"{beh}: event file must contain BOTH post (mask=True) and pre "
            f"(mask=False) events; got {int(full_mask.sum())} post / "
            f"{int((~full_mask).sum())} pre. Regenerate events via load_events "
            f"(needs the PRE_WORD copies) — looks like a "
            "pre-item-4 event file."
        )
    post_events = events[full_mask].copy(); post_events.attrs = dict(events.attrs)
    post_events.attrs["mask"] = full_mask[full_mask]
    pre_events = events[~full_mask].copy(); pre_events.attrs = dict(events.attrs)
    pre_events.attrs["mask"] = full_mask[~full_mask]

    post_onsets = np.asarray(post_events["eegoffset"])
    pre_onsets = np.asarray(pre_events["eegoffset"])
    if post_onsets.shape != pre_onsets.shape or not np.array_equal(post_onsets, pre_onsets):
        raise ValueError(
            f"{beh}: PRE and POST events must share onsets row-for-row (PRE_* are "
            f"copies of WORD); {post_onsets.shape[0]} post vs "
            f"{pre_onsets.shape[0]} pre, content mismatch — malformed event file."
        )

    post_eeg, _ = get_beh_eeg(dfrow, post_events, post_load_win, real_data_buffer_ms, simulation_tag)
    pre_eeg, _ = get_beh_eeg(dfrow, pre_events, pre_win, real_data_buffer_ms, simulation_tag)
    # the buffer extends past the window, so a short axis means boundary clipping
    _assert_time_axis_covers(np.asarray(post_eeg.time), post_load_win[0], post_load_win[1], f"{beh} post")
    _assert_time_axis_covers(np.asarray(pre_eeg.time), pre_win[0], pre_win[1], f"{beh} pre")
    return pre_eeg, post_eeg


def stars(q):
    """Significance stars from a (corrected) p-value."""
    if not np.isfinite(q): return ""
    if q < 0.001: return "***"
    if q < 0.01:  return "**"
    if q < 0.05:  return "*"
    return ""


# =============================================================================
# ROI analysis layer
# =============================================================================
# Shared by the ROI plot scripts.
# Nothing here imports the build or plot scripts; the dependency runs one way.

# --- Burke ROI vocabulary ----------------------------------------------------
# The 6 Burke lobes, hemispheres pooled ('B-<lobe>'), in plotting order.
LOBES: list[str] = ["frontal", "temporal", "parietal", "occipital", "limbic",
                    "hippocampus"]
ROI_ORDER: list[str] = [f"B-{lobe}" for lobe in LOBES]

# Okabe-Ito, one hue per Burke lobe (CVD-safe).
LOBE_COLORS: dict[str, str] = {
    "frontal": "#0072B2",
    "temporal": "#E69F00",
    "parietal": "#009E73",
    "occipital": "#CC79A7",
    "limbic": "#56B4E9",
    "hippocampus": "#D55E00",
}


def present_rois(tbl: pd.DataFrame) -> list[str]:
    """The ROIs in tbl["roi"], in ROI_ORDER."""
    return [r for r in ROI_ORDER if r in set(tbl["roi"])]


def roi_color(roi: str) -> Any:
    """'B-<lobe>' -> its lobe colour."""
    return LOBE_COLORS.get(roi.split("-", 1)[1], "0.5")

# Minimum subjects per test / drawn ROI; a subject needs only 1 electrode in a
# region.
MIN_SUBJECTS_ROI: int = 30     # region-level tests (ROIs, subregions, bins)
_HERE = os.path.dirname(os.path.abspath(__file__))


def load_burke_maps() -> dict[str, str]:
    """{region label: burke lobe} from region_to_burke_lobe.csv."""
    lobe_table = pd.read_csv(join(_HERE, "region_to_burke_lobe.csv"))
    return lobe_table.set_index("region")["burke_lobe"].to_dict()


def roi_of_reg_full(reg_full: Any, lobe_of: dict[str, str]) -> NDArrayAny:
    """Map each 'L amygdala' / 'R hippocampus' / nan label to a Burke ROI, hemispheres
    pooled (e.g. 'B-temporal'), or None when the region has no Burke lobe.

    Region LABELS come from the repo's canonical type-aware cascade
    (helper.regionalize_electrodes_by_type): depths from VOLUMETRIC atlases,
    grid/strip from SURFACE atlases. That is independent of the coordinate
    policy in pair_xyz_lead -- labels and geometry are separate.
    """
    out: list[str | None] = []
    for label in np.asarray(reg_full, dtype=object):
        if not isinstance(label, str) or " " not in label:
            out.append(None)
            continue
        hemi, region = label.split(" ", 1)
        lobe = lobe_of.get(region, "")
        out.append(f"B-{lobe}" if (lobe in LOBES and hemi in ("L", "R")) else None)
    return np.array(out, dtype=object)


# --- pair geometry -----------------------------------------------------------
def pair_xyz_lead(dfrow: pd.Series) -> tuple[NDArrayAny, NDArrayAny]:
    """(N,3) pair centroid MNI coords and (N,) lead prefix for a session's pairs.

    The BIDS electrode table gives every contact in one space
    (MNI152NLin6ASym), so every pair centroid -- depth, grid or strip -- lives
    in the same frame and any two are directly comparable.
    """
    pairs = helper.get_pairs(dfrow)
    xyz = pairs[["mni.x", "mni.y", "mni.z"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    lead = pairs["label"].str.extract(r"^([A-Za-z]+)")[0].to_numpy()
    return xyz, lead


dfrow_from_sid = get_dfrow   # stored `sid` tuple -> the dfrow the loaders expect

# --- per-ROI statistics ------------------------------------------------------
def mean_ci(v: Any, conf: float = 0.95) -> tuple[float, float]:
    """(mean, half-width of the t-based CI). Half-width is nan for n < 2."""
    v = np.asarray(v, float)
    if v.size < 2:
        return (float(v.mean()) if v.size else np.nan), np.nan
    sem = float(np.std(v, ddof=1) / np.sqrt(v.size))
    return float(np.mean(v)), float(tdist.ppf(0.5 + conf / 2, v.size - 1) * sem)


def roi_stats(tbl: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Per-ROI n / mean / SEM / CI / median / IQR + one-sample t vs 0, BH-FDR over ROIs.

    `tbl` is one row per (subject, ROI). Every measure is a within-subject contrast
    (Cohen's d, a lag, an r), so the one-sample t on it is the paired t.
    """
    rows: list[dict[str, Any]] = []
    tested: list[str] = []
    pvals: list[float] = []
    for roi in present_rois(tbl):
        values = tbl.loc[tbl["roi"] == roi, measure].dropna().to_numpy(float)
        t = p = np.nan
        # t is undefined at zero variance (would return nan + RuntimeWarning)
        if values.size >= MIN_SUBJECTS_ROI and np.std(values, ddof=1) > 0:
            res = ttest_1samp(values, 0.0)
            t, p = float(res.statistic), float(res.pvalue)
            tested.append(roi)
            pvals.append(p)
        mean, ci_half = mean_ci(values)
        rows.append({
            "roi": roi, "n_subjects": int(values.size),
            "mean": mean,
            "sem": (float(np.std(values, ddof=1) / np.sqrt(values.size))
                    if values.size > 1 else np.nan),
            "ci95_lo": mean - ci_half, "ci95_hi": mean + ci_half,
            "median": float(np.median(values)) if values.size else np.nan,
            "q25": float(np.percentile(values, 25)) if values.size else np.nan,
            "q75": float(np.percentile(values, 75)) if values.size else np.nan,
            "t": t, "p": p, "q": np.nan,
        })
    out = pd.DataFrame(rows).set_index("roi")
    if pvals:
        q = multipletests(np.asarray(pvals), method="fdr_bh")[1]
        out.loc[tested, "q"] = q
    return out.reset_index()


# --- ROI figures -------------------------------------------------------------
def _roi_positions(roi_order: Sequence[str]) -> list[float]:
    """x positions: one per region, in LOBES order."""
    return [1.3 * LOBES.index(r.split("-", 1)[1]) for r in roi_order]


def _roi_axis_furniture(ax: Any, pos: Sequence[float], roi_order: Sequence[str]) -> None:
    """Shared axis dress: 0 line, region names (lobe colour) under each box."""
    ax.axhline(0, color="0.7", lw=0.9, zorder=0)
    ax.set_xlim(min(pos) - 0.7, max(pos) + 0.7)
    ax.set_xticks(list(pos))
    ax.set_xticklabels([""] * len(pos), color="0.35")
    for lobe in LOBES:
        xs = [x for x, r in zip(pos, roi_order) if r.split("-", 1)[1] == lobe]
        if xs:
            name = "Hippo-\ncampus" if lobe == "hippocampus" else lobe.capitalize()   # fits the compact bars
            ax.annotate(name, (float(np.mean(xs)), 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -22), textcoords="offset points", ha="center", va="top",
                        fontweight="bold", color=LOBE_COLORS.get(lobe, "k"))
    ax.set_axisbelow(True)

def roi_panel(
    ax: Any, tbl: pd.DataFrame, measure: str, rng: Any,
    stats: pd.DataFrame | None = None,
    ylim: tuple | None = None,
) -> list[float]:
    """One region panel over the per-subject values in `tbl[measure]`:
    median/IQR box + 1.5*IQR whiskers + mean diamond + subject points.
    `ylim` (bottom, top; None keeps auto) crops the axis where the data go past it (never
    extends it); stars stay at its edge."""
    data: list[NDArrayAny] = []
    colors: list[str] = []
    roi_order = present_rois(tbl)
    pos = _roi_positions(roi_order)
    for roi in roi_order:
        data.append(tbl.loc[tbl["roi"] == roi, measure].dropna().to_numpy(float))
        colors.append(roi_color(roi))

    drawn = [i for i, v in enumerate(data) if v.size >= MIN_SUBJECTS_ROI]

    if drawn:          # boxplot([]) raises in matplotlib >= 3.9
        bp = ax.boxplot([data[i] for i in drawn],
                        positions=[pos[i] for i in drawn],
                        widths=0.62, showfliers=False, patch_artist=True,
                        medianprops=dict(color="0.15", lw=1.6),
                        whiskerprops=dict(color="0.45", lw=1.0),
                        capprops=dict(color="0.45", lw=1.0))
        for patch, i in zip(bp["boxes"], drawn):
            patch.set_facecolor(colors[i])
            patch.set_alpha(0.35)
            patch.set_edgecolor(colors[i])
            patch.set_linewidth(1.4)

    # subject points first, so the estimate sits on top; smaller and fainter at
    # the full 120-290 subjects per ROI.
    n_max = max((v.size for v in data), default=0)
    dot_size, dot_alpha = (9, 0.55) if n_max <= 40 else (4, 0.25)
    for i, values in enumerate(data):
        if values.size == 0:
            continue
        jittered_x = pos[i] + rng.uniform(-0.16, 0.16, values.size)
        ax.scatter(jittered_x, values, s=dot_size, color=colors[i], alpha=dot_alpha, linewidths=0,
                   zorder=3)

    for i in drawn:
        ax.scatter([pos[i]], [float(np.mean(data[i]))], marker="D", s=26,
                   facecolor="white", edgecolor="0.15", linewidths=1.2, zorder=4)

    _roi_axis_furniture(ax, pos, roi_order)
    bottom, top = ax.get_ylim()
    if ylim:
        bottom, top = (max(bottom, ylim[0] if ylim[0] is not None else bottom),
                       min(top, ylim[1] if ylim[1] is not None else top))
        ax.set_ylim(bottom, top)
    _annotate_counts_and_stars(
        ax, pos, roi_order,
        n=[v.size for v in data],
        tops=[min(float(np.max(v)), top) if v.size else np.nan for v in data],
        stats=stats)
    return pos

def legible(fig: Any, print_width_in: float, pt: float = 7, title_pt: float = 8) -> None:
    """One text size across the proposal: every text (labels, ticks, legends, stars) prints at pt points and titles at
    title_pt once the figure is printed print_width_in inches wide."""
    scale = fig.get_figwidth() / print_width_in
    for text in fig.findobj(plt.Text):
        text.set_fontsize(pt * scale)
    for ax in fig.axes:   # tick labels drawn later are made from tick_params, not from the existing ones
        ax.tick_params(labelsize=pt * scale)
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_fontsize(title_pt * scale)
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(title_pt * scale)


def roi_dot_panel(ax: Any, stats: dict[str, pd.DataFrame], ylabel: str) -> None:
    """Several measures on one axis: one x category per measure ({label: roi_stats table}), in each a
    cluster of lobe dots, across-subject mean +/- SEM, FDR stars above."""
    for k, roi_table in enumerate(stats.values()):
        stats_by_roi = roi_table.set_index("roi")
        for j, lobe in enumerate(LOBES):
            if f"B-{lobe}" not in stats_by_roi.index:
                continue
            row = stats_by_roi.loc[f"B-{lobe}"]; x = k + (j - (len(LOBES) - 1) / 2) * 0.11
            ax.errorbar(x, row["mean"], yerr=row["sem"], fmt="o", ms=5, color=LOBE_COLORS[lobe], lw=1.2,
                        label=lobe.capitalize() if k == 0 else None)
            ax.annotate(stars(float(row["q"])), (x, row["mean"] + row["sem"]), textcoords="offset points", xytext=(0, 2),
                        ha="center", va="bottom")
    ax.axhline(0, color="0.5", lw=0.8); ax.set_xticks(range(len(stats)), list(stats))
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")


def _annotate_counts_and_stars(
    ax: Any, pos: Sequence[float], roi_order: Sequence[str],
    n: Sequence[int], tops: Sequence[float], stats: pd.DataFrame | None,
) -> None:
    """n inside the axes at the bottom, FDR stars just past each ROI's estimate."""
    stats_by_roi = None if stats is None else stats.set_index("roi")
    for i, roi in enumerate(roi_order):
        if not n[i]:
            continue
        ax.annotate(f"{int(n[i])}", (pos[i], 0.015),
                    xycoords=("data", "axes fraction"), ha="center",
                    va="bottom", color="0.45")
        if stats_by_roi is None or n[i] < MIN_SUBJECTS_ROI or roi not in stats_by_roi.index \
                or not np.isfinite(tops[i]):
            continue
        star = stars(float(stats_by_roi.loc[roi, "q"]))
        if star:
            ax.annotate(star, (pos[i], tops[i]), textcoords="offset points",
                        xytext=(0, 5), ha="center", va="bottom",
                        fontweight="bold", color="k")

def table_path(path: str) -> str:
    """Where a table (CSV) belongs: the same path with its first 'figures' directory (or 'figures.<suffix>') replaced
    by 'results', so figures/ holds figures only; the directory is created."""
    parts = list(Path(path).parts)
    i = next((k for k, part in enumerate(parts) if part.split(".")[0] == "figures"), None)   # figures.smokescreen too
    if i is not None:
        parts[i] = parts[i].replace("figures", "results", 1)
    out = Path(*parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    return str(out)

# --- session dispatch ---------------------------------------------------------
def load_sess_list(
    root_dir_: str, n_sessions: int | None = None,
    n_subjects: int | None = None, subjects: Sequence[str] | None = None,
) -> list[pd.Series]:
    """Included sessions from sess_list_df.json, optionally subset.

    --subjects: only these. --n-sessions N: the first N rows. --n-subjects K: every
    session of the first K subjects (so a subject is never half-computed).
    """
    df = (pd.read_json(join(root_dir_, "sess_list_df.json"))
            .query("include == True"))
    if subjects:
        df = df[df["sub"].isin(subjects)]
    if n_subjects is not None:
        first_k = df["sub"].drop_duplicates().iloc[:n_subjects]
        df = df[df["sub"].isin(first_k)]
    elif n_sessions is not None:
        df = df.iloc[:n_sessions]
    return [row for _, row in df.iterrows()]


def session_files(d: Any, suffix: str, n_sessions: int | None = None) -> list[Path]:
    """Sorted per-session files `<ftag><suffix>` in d, for sessions INCLUDED in
    root_dir's sess_list_df.json only, so stale files of excluded sessions are
    never aggregated. Smokescreen (WOA_SMOKESCREEN): smokescreen_n_subjects random subjects (seed 0)."""
    included = pd.read_json(join(root_dir, "sess_list_df.json")).query("include == True")
    if os.environ.get("WOA_SMOKESCREEN"):
        subjects = sorted(included["sub"].unique())
        n = min(int(get_default("smokescreen_n_subjects")), len(subjects))
        included = included[included["sub"].isin(np.random.default_rng(0).choice(subjects, n, replace=False))]
    keep = {f"{r.sub}_{r.exp}_{r.sess}" for r in included.itertuples()}
    return [f for f in sorted(Path(d).glob(f"*{suffix}")) if f.name[:-len(suffix)] in keep][:n_sessions]


def _sid_str(row: Any) -> str:
    """Label one work item for an error message.

    Items are usually session rows, but the dispatchers also take plain values
    (a file path, an (index, path) tuple) when a script's unit of work is not a
    dfrow -- fall back to str() rather than raising inside the error handler.
    """
    if row is None:
        return "<unknown>"
    try:
        return f"{row['sub']}_{row['exp']}_{row['sess']}"
    except Exception:
        return str(row)


def _run_item(args: tuple[Callable[..., Any], Any, dict[str, Any]]) -> tuple[Any, Any, Exception | None]:
    """One work item in a worker process; the exception is returned, not raised."""
    fn, item, kwargs = args
    try:
        return item, fn(item, **kwargs), None
    except Exception as e:
        return item, None, e


def run_sessions(
    fn: Callable[..., Any], sess_list: Sequence[Any], desc: str,
    workers: int = 1, quiet: bool = False, **kwargs: Any,
) -> None:
    """Run `fn(item, **kwargs)` over `sess_list`, `workers` items at a time.

    workers=1 runs in this process; more spreads the items over that many
    worker processes (`fn` must then be importable, i.e. live in a .py file).
    A failing item is reported and skipped, never fatal. quiet=True drops the
    per-item [ok] line.
    """
    from tqdm.auto import tqdm

    jobs = [(fn, item, kwargs) for item in sess_list]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(max_workers=min(workers, max(len(jobs), 1)))
        results: Iterable[Any] = pool.map(_run_item, jobs)
    else:
        pool = None
        results = map(_run_item, jobs)

    n_ok, n_err = 0, 0
    # Overwritten each run, one capped line per failure: bounded, and never stale.
    log_path = Path(root_dir, "logs", "_".join(desc.lower().split()) + "_errors.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w")
    pbar = tqdm(results, total=len(jobs), desc=f"{desc} ({workers} worker{'s' if workers > 1 else ''})")
    for item, res, err in pbar:
        if err is None:
            n_ok += 1
            if not quiet:
                pbar.write(f"[ok] {res}")
        else:
            n_err += 1
            line = f"sess={_sid_str(item)}: {err!r}"[:500]
            pbar.write(f"[error] {line}")
            log.write(line + "\n")
        pbar.set_postfix(ok=n_ok, err=n_err)
    log.close()
    if pool is not None:
        pool.shutdown()
    print(f"[{desc}] done: ok={n_ok}, err={n_err}" + (f" (errors: {log_path})" if n_err else ""))


def run_compute_stage(
    fn: Callable[..., str], desc: str, root_dir_: str,
    n_sessions: int | None = None, n_subjects: int | None = None,
    workers: int = 1, subjects: Sequence[str] | None = None, **kwargs: Any,
) -> None:
    """Select the sessions and run `fn` over them."""
    sess_list = load_sess_list(root_dir_, n_sessions=n_sessions,
                               n_subjects=n_subjects, subjects=subjects)
    n_subj = len({r["sub"] for r in sess_list})
    print(f"[stage] {len(sess_list)} sessions ({n_subj} subjects)")
    if workers > 1:
        helper.prefetch_bids(sess_list)
    run_sessions(fn, sess_list, desc, workers=workers, **kwargs)


def add_common_args(p: Any, compute: bool = True) -> Any:
    """CLI flags shared by the build scripts (paths, subsetting, parallelism)."""
    p.add_argument("--root-dir", default=None,
                   help="source data dir; defaults to fc.root_dir (SCRATCH_DIR)")
    p.add_argument("--save-root", default=None,
                   help="where per-session pickles live; defaults to --root-dir")
    p.add_argument("--n-sessions", type=int, default=None,
                   help="use only the first N sessions")
    p.add_argument("--simulation-tag", default=None,
                   help="replace the EEG with this config/simulation_config.yaml DGP; "
                        "pickles go to <root-dir>/sim/<tag>")
    if compute:
        p.add_argument("--n-subjects", type=int, default=None,
                       help="compute all sessions of the first K subjects")
        p.add_argument("--subjects", nargs="+", default=None,
                       help="compute only these subjects' sessions (run_streamed.sh: the batch)")
        p.add_argument("--workers", type=int, default=1,
                       help="sessions computed at once in separate processes "
                            "(1 = in this process); budget a few GB of RAM each")
    return p


def plot_args(doc: str, out_dir: str, **extra: Any) -> tuple[Any, str]:
    """CLI shared by the plot_*.py scripts -> (args, save_root). `extra`:
    {flag: argparse kwargs} for script-specific options."""
    import argparse
    p = argparse.ArgumentParser(description=doc.splitlines()[0])
    add_common_args(p, compute=False)
    p.add_argument("--out-dir", default=out_dir)
    for flag, kw in extra.items():
        p.add_argument(flag, **kw)
    args = p.parse_args()
    return args, resolve_roots(args)[1]


def resolve_roots(args: Any) -> tuple[str, str]:
    """(root_dir, save_root) from --root-dir / --save-root; point helper at them."""
    global root_dir
    root_dir = args.root_dir or root_dir
    tag = getattr(args, "simulation_tag", None)   # simulated pickles never share the real cache (full cohort: same thresholds)
    save_root = getattr(args, "save_root", None) or (join(root_dir, "sim", tag) if tag else root_dir)
    helper.root_dir = root_dir
    print(f"[setup] root_dir  = {root_dir}")
    print(f"[setup] save_root = {save_root}")
    return root_dir, save_root
