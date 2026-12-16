"""plot_study_figure.py -- electrode coverage (Fig. 1B), the site maps (Fig. 2C-D) and an example high-gamma response (Fig. 1C).

  coverage  every analyzed bipolar pair (subject x label, deduplicated over sessions) at
            its MNI centroid on a glass brain, coloured by Burke lobe (hemispheres pooled);
            pairs with no lobe in grey. Legend gives subjects / electrodes per lobe (all
            pairs); pairs > MAX_OUTSIDE_MM outside the MNI152 brain mask (failed MNI
            registration; labels are native-space, so analyses are unaffected) not drawn.
  sites     the pairs with a lobe, smoothed on the cortical surface (surface_map): site_power =
            high-gamma Cohen's d (Δ word, mean over sessions; 2C); site_latency = responsive pairs' mean
            cross-correlation latency (plot_timing's electrode_latency.csv; 2D). Printed per lobe: share of increasing / decreasing pairs (plot_latency.responsive each
            way; the direction a pair has in more than half its sessions, else none).
  example   one responsive electrode (plot_latency.responsive; default: the occipital
            electrode with the largest Cohen's d among sessions with >= 200 trials):
            event-mean high-gamma power (/ word-off mean), 95% CI (t-based), word off and word on
            shaded; dashed: the electrode's cross-correlation latency (as the site map).

  counts    results/study/site_counts.csv: the cohort (subjects, sessions, electrodes), then per lobe and overall the
            electrodes with a lobe and how many increase / decrease (the paper's counts and shares).

    python plot_study_figure.py [--example SUB_EXP_SESS LABEL]
"""
from __future__ import annotations

import functools
import os
from os.path import dirname, join

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nilearn import datasets, plotting, surface
from scipy.spatial import cKDTree
from tqdm.auto import tqdm

import project_paths

import fc_comparison_functions as fc
from compute import power_dir
from plot_latency import responsive

MIN_TRIALS_EXAMPLE = 200
MAX_OUTSIDE_MM = 10
SMOOTH_MM, MIN_WEIGHT = 10, 3   # site maps: Gaussian kernel SD (mm); minimum summed kernel weight per vertex (~electrodes)


def electrode_table(files: list) -> pd.DataFrame:
    """One row per session x pair: sid, label, MNI centroid, lobe, responsive, direction (1, -1, 0), Cohen's d."""
    lobe_of, rows = fc.load_burke_maps(), []
    for f in tqdm(files, desc="sessions"):
        p = fc.load_pickle(str(f))
        xyz, _ = fc.pair_xyz_lead(fc.dfrow_from_sid(p["sid"]))
        if len(xyz) != len(p["labels"]):
            continue
        roi, resp, dec = fc.roi_of_reg_full(p["reg_full"], lobe_of), responsive(p), responsive(p, "less")
        for c, label in enumerate(p["labels"]):
            rows.append((f.name, str(p["sid"][0]), str(label), *xyz[c],
                         roi[c].split("-", 1)[1] if roi[c] else "", bool(resp[c]), int(resp[c]) - int(dec[c]),
                         float(p["cohens_d"][c]), int(p["n_hi"])))
    return pd.DataFrame(rows, columns=["file", "sub", "label", "x", "y", "z", "lobe",
                                       "responsive", "direction", "cohens_d", "n_trials"])


@functools.lru_cache
def _brain_distance() -> tuple[np.ndarray, np.ndarray]:
    """(mm outside the MNI152 brain mask per voxel, the mask's affine), computed once."""
    from nilearn.datasets import load_mni152_brain_mask
    from scipy.ndimage import distance_transform_edt
    mask_img = load_mni152_brain_mask(resolution=1)
    return distance_transform_edt(mask_img.get_fdata() == 0), mask_img.affine


def outside_brain(xyz: np.ndarray) -> np.ndarray:
    """(n,) True where an MNI point is > MAX_OUTSIDE_MM outside the MNI152 brain mask."""
    dist, affine = _brain_distance()
    ijk = np.rint(np.c_[xyz, np.ones(len(xyz))] @ np.linalg.inv(affine).T)[:, :3].astype(int)
    return dist[tuple(np.clip(ijk, 0, np.array(dist.shape) - 1).T)] > MAX_OUTSIDE_MM


def glass_brain(ax_fig: plt.Figure, el: pd.DataFrame, groups: list) -> np.ndarray:
    """Pairs (rows of el: x, y, z) on a glass brain; groups = [(row mask, colour or (n, 4) colours of all rows, size,
    alpha)] in drawing order. Pairs outside the brain are not drawn (returned)."""
    outside = outside_brain(el[["x", "y", "z"]].to_numpy(float))
    display = plotting.plot_glass_brain(None, display_mode="lzr", figure=ax_fig, alpha=0.3)
    for mask, color, size, alpha in groups:
        keep = np.asarray(mask) & ~outside
        display.add_markers(el.loc[keep, ["x", "y", "z"]].to_numpy(float), marker_size=size, alpha=alpha,
                            marker_color=color[keep] if np.ndim(color) == 2 else color)
    return outside


def coverage(ax_fig: plt.Figure, el: pd.DataFrame, path: str) -> None:
    el = el.drop_duplicates(["sub", "label"]).dropna(subset=["x", "y", "z"]).reset_index(drop=True)
    outside = glass_brain(ax_fig, el, [(el.lobe == lobe, fc.LOBE_COLORS.get(lobe, "0.75"), 0.4, 0.35 if lobe else 0.2)
                                       for lobe in [""] + fc.LOBES])
    handles = [plt.Line2D([], [], ls="", marker="o", color=fc.LOBE_COLORS[lobe],
                          label=f"{lobe.capitalize()} ({el.loc[el.lobe == lobe, 'sub'].nunique()} subj., "
                                f"{(el.lobe == lobe).sum():,} el.)") for lobe in fc.LOBES]
    ax_fig.legend(handles=handles, loc="upper center", ncol=2, markerscale=1.5, columnspacing=1,
                  bbox_to_anchor=(0.5, 0.02))   # below the brains
    fc.legible(ax_fig, 6.5 * 0.65)   # printed width (in): draft2 Fig. 1B
    ax_fig.savefig(f"{path}.png")
    print(f"[coverage] {len(el):,} electrodes, {el['sub'].nunique()} subjects; not drawn (> {MAX_OUTSIDE_MM} mm "
          f"outside the brain): {outside.sum()} from {el.loc[outside, 'sub'].nunique()} subjects -> {path}.png")


def surface_map(el: pd.DataFrame, column: str, label: str, path: str, cmap: str = "RdBu_r") -> None:
    """Electrode values on the fsaverage5 pial surface, each electrode on its own hemisphere: per vertex, the
    Gaussian-weighted mean (SD SMOOTH_MM) of the electrodes within 3 SD, blank where their summed weight < MIN_WEIGHT.
    Left, top, right views (as the glass brain); blue-white-red around 0 (98th percentile of |value|), any other cmap:
    2nd-98th percentile."""
    el = el.dropna(subset=["x", "y", "z", column])
    el = el[~outside_brain(el[["x", "y", "z"]].to_numpy(float))]
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    values = {}
    for hemi, side in (("left", el["x"] < 0), ("right", el["x"] >= 0)):
        vertices, _ = surface.load_surf_mesh(fs[f"pial_{hemi}"])
        near = cKDTree(vertices).sparse_distance_matrix(cKDTree(el.loc[side, ["x", "y", "z"]].to_numpy(float)),
                                                        3 * SMOOTH_MM, output_type="coo_matrix")
        w = np.exp(-near.data ** 2 / (2 * SMOOTH_MM ** 2))
        total = np.bincount(near.row, w, len(vertices))
        values[hemi] = np.bincount(near.row, w * el.loc[side, column].to_numpy(float)[near.col], len(vertices)) / np.maximum(total, 1e-12)
        values[hemi][total < MIN_WEIGHT] = np.nan
    both = np.r_[values["left"], values["right"]]
    lim = np.nanpercentile(np.abs(both), 98) if cmap == "RdBu_r" else None
    vmin, vmax = (-lim, lim) if lim else np.nanpercentile(both, [2, 98])
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3), subplot_kw={"projection": "3d"})
    for ax, hemis, view in ((axes[0], ["left"], "lateral"), (axes[1], ["left", "right"], "dorsal"), (axes[2], ["right"], "lateral")):
        for hemi in hemis:
            plotting.plot_surf(fs[f"pial_{hemi}"], values[hemi], bg_map=fs[f"sulc_{hemi}"], hemi=hemi, view=view, cmap=cmap,
                               vmin=vmin, vmax=vmax, axes=ax, darkness=0.5, colorbar=False)
        ax.set_box_aspect(None, zoom=1.4)
    axes[1].set(xlim=(-70, 70), ylim=(-105, 70), zlim=(-50, 80)); axes[1].view_init(elev=90, azim=-90)   # front up, left on the left
    for x, side in ((0.41, "L"), (0.59, "R")):   # as the glass brain (coverage)
        fig.text(x, 0.97, side, ha="center", va="top")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0.22, wspace=0)
    colorbar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(vmin, vmax), cmap), cax=fig.add_axes([0.3, 0.14, 0.4, 0.04]),
                            orientation="horizontal")
    colorbar.set_label(label)
    fc.legible(fig, 6.5 * 0.49)   # printed width in the paper (in)
    fig.savefig(f"{path}.png"); plt.close(fig)


def site_table(el: pd.DataFrame) -> pd.DataFrame:
    """One row per pair with a lobe: MNI centroid, lobe, d, direction (see the module docstring)."""
    def majority(v: pd.Series) -> int:
        counts = v.value_counts()
        return int(counts.index[0]) if counts.iloc[0] > len(v) / 2 else 0
    sites = (el[el["lobe"] != ""].dropna(subset=["x", "y", "z"]).groupby(["sub", "label"])
             .agg(x=("x", "first"), y=("y", "first"), z=("z", "first"), lobe=("lobe", "first"), d=("cohens_d", "mean"),
                  direction=("direction", majority)).reset_index())
    return sites


def counts_table(el: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """The cohort, then per lobe and overall ('all'): subjects, electrodes, increasing / decreasing electrodes and shares."""
    sex = pd.concat(pd.read_csv(f, sep="\t") for f in project_paths.get("bids_cache").glob("ds*/participants.tsv"))
    sex = sex.assign(sub=sex["participant_id"].str.removeprefix("sub-")).drop_duplicates("sub").set_index("sub")["sex"]
    sex = sex.reindex(el["sub"].unique())   # the OpenNeuro participants files (FR1, catFR1, pyFR)
    cohort = pd.DataFrame({"subjects": el["sub"].nunique(), "sessions": el["file"].nunique(),
                           "electrodes": len(el.drop_duplicates(["sub", "label"])),
                           "female": (sex == "F").sum(), "male": (sex == "M").sum()}, index=["cohort"])
    by_lobe = pd.concat([sites.assign(lobe="all"), sites]).groupby("lobe").agg(
        subjects=("sub", "nunique"), electrodes=("label", "size"),
        increase=("direction", lambda v: (v == 1).sum()), decrease=("direction", lambda v: (v == -1).sum())).reindex(["all", *fc.LOBES])
    by_lobe = by_lobe.assign(increase_share=by_lobe["increase"] / by_lobe["electrodes"], decrease_share=by_lobe["decrease"] / by_lobe["electrodes"])
    return pd.concat([cohort, by_lobe]).rename_axis("group")


def example(el: pd.DataFrame, files: dict, pick: list | None, path: str, lat: pd.DataFrame) -> None:
    if pick:
        row = el[(el["file"].str.startswith(pick[0] + "_")) & (el["label"] == pick[1])].iloc[0]
    else:
        candidates = el[el.responsive & (el.lobe == "occipital") & (el.n_trials >= MIN_TRIALS_EXAMPLE)]
        row = candidates.loc[candidates["cohens_d"].idxmax()]
    p = fc.load_pickle(str(files[row["file"]]))
    ch = list(map(str, p["labels"])).index(row["label"])
    step = float(p["env_step_ms"])
    on = np.asarray(p["env_hi"], float)[:, ch]                       # (E, T), relative to the word-off mean
    off = np.asarray(p["env_lo"], float)[:, ch]
    t_on = p["env_hi_t0_ms"] + step * (np.arange(on.shape[-1]) + 0.5)
    t_off = p["env_lo_t0_ms"] + step * (np.arange(off.shape[-1]) + 0.5)
    base = np.nanmean(off)

    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.axvspan(-700, -100, color="#e8b4a0", alpha=0.4, lw=0)
    ax.axvspan(0, 600, color="#a8e6b8", alpha=0.4, lw=0)
    for times, env in ((t_off, off), (t_on, on)):
        mean, ci = np.nanmean(env, 0), np.array([fc.mean_ci(samples)[1] for samples in env.T])
        ax.fill_between(times, mean - ci, mean + ci, color="0.6", lw=0)
        ax.plot(times, mean, color="k", lw=1.2)
    ax.axhline(base, color="0.4", lw=0.8, ls=":")
    ax.axvline(0, color="k", lw=0.8)
    latency = (lat.drop_duplicates(["sub", "label"])   # a label can sit in two lobes across sessions (e.g. R1247P RD3-RD4)
               .set_index(["sub", "label"])["lat"].get((row["sub"], row["label"]), np.nan))   # the electrode's (site map 2D)
    ax.axvline(latency, color="C3", lw=1, ls="--")
    ylim = ax.get_ylim()
    ax.text(latency + 25, ylim[0] + 0.75 * (ylim[1] - ylim[0]), f"Latency\n{latency:.0f} ms", color="C3", ha="left", va="top")
    ax.text(-400, ylim[1], "Word off", ha="center", va="top")
    ax.text(300, ylim[1], "Word on", ha="center", va="top")
    ax.set_ylim(ylim)
    ax.set(xlabel="Time from word onset (ms)", ylabel="Normalized high-gamma power", xlim=(-700, 1000))
    fc.legible(fig, 6.5 * 0.4)   # printed width (in): draft2 Fig. 1C
    fig.savefig(f"{path}.png")
    print(f"[example] {row['file']} {row['label']} ({p['reg_full'][ch]}), d = {row['cohens_d']:.2f}, "
          f"{len(on)} trials -> {path}.png")


def main() -> None:
    args, save_root = fc.plot_args(__doc__, join("figures", "study"), **{
        "--example": dict(nargs=2, metavar=("SUB_EXP_SESS", "LABEL"), help="e.g. R1001P_FR1_0 LO1-LO2")})
    os.makedirs(args.out_dir, exist_ok=True)
    files = fc.session_files(power_dir(save_root, "word_on", "high_gamma"), "_power.pkl", args.n_sessions)
    el = electrode_table(files)
    coverage(plt.figure(figsize=(9, 3.2)), el, join(args.out_dir, "coverage"))
    sites = site_table(el)
    counts = counts_table(el, sites)
    counts.to_csv(fc.table_path(join(args.out_dir, "site_counts.csv")))
    print(counts.round(3).to_string())
    surface_map(sites, "d", "High-gamma power, Δ word (Cohen's d)", join(args.out_dir, "site_power"))
    lat = pd.read_csv(fc.table_path(join(dirname(args.out_dir), "timing", "electrode_latency.csv")))   # plot_timing
    lat[["sub", "label"]] = lat["el"].str.split("|", n=1, expand=True)
    surface_map(sites.merge(lat[["sub", "label", "lat"]], on=["sub", "label"]), "lat", "High-gamma latency (ms)",
                join(args.out_dir, "site_latency"), cmap="Reds_r")   # early = most intense
    example(el, {f.name: f for f in files}, args.example, join(args.out_dir, "example_response"), lat)


if __name__ == "__main__":
    main()
