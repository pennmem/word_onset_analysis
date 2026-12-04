"""plot_epoch_network.py -- time-resolved synchrony network (Rao et al. 2025 hubs,
Solomon et al. 2017 style), alpha ciPLV and high-gamma AEC-c, 200 ms epochs.

Per subject and region pair, the mean per-epoch change (epoch minus the mean of
three word-off epochs; compute.py) over the pair's electrode pairs. Hubs (Rao et al.
2025): a region's mean change over its connections (pairs with >= MIN_SUBJECTS_PAIR
subjects), one-sample t vs 0 across subjects, Holm over regions x epochs (each hub x
epoch is reported as its own result); edges: each hub's top-5 connections
(fc.epoch_network_figure; alpha only), 12 ROIs. Supplement: relative hubs, a region's
mean change minus that over all connections not involving it (stands out from the
network-wide change), as a ROI x epoch t map, Holm.
-> figures/burke_roi_synchrony/roi_synchrony_epochs_word_on_alpha.png (windows in two rows),
   roi_synchrony_epochs_word_on_relative.png (relative hubs)

Proposal Fig. 3C (--timing only): high-gamma AEC-c change per region pair and epoch inside the word-on window,
rows ordered by the epoch of the pair's largest change -> figures/burke_roi_synchrony/sync_timing.png.

    python plot_epoch_network.py [--simulation-tag TAG] [--timing]
"""
from __future__ import annotations

import os
from os.path import join

import numpy as np
import pandas as pd

import fc_comparison_functions as fc
from compute import cond_dir

BEH, BANDS = "word_on", ("alpha", "high_gamma")


def epoch_table(save_root: str, band: str, metric: str, lobe_of: dict, n_sessions=None):
    """(per subject x region pair 'a|b' x epoch start mean change, region centroids
    = mean MNI of their electrodes, with lobe). Regions: 12 ROIs."""
    rows, xyz_rows = [], []
    for f in fc.session_files(cond_dir(save_root, BEH, "diff", band), "_fc_mats.pkl", n_sessions):
        mat = fc.load_pickle(str(f))
        epochs = mat.get(f"{metric}_epochs")
        if epochs is None:
            continue
        xyz, _ = fc.pair_xyz_lead(fc.dfrow_from_sid(mat["sid"]))
        roi = fc.roi_of_reg_full(mat["reg_full"], lobe_of, pool=False)
        lobe = [r and r.split("-", 1)[1] for r in roi]
        el_a, el_b = np.triu_indices(len(roi), 1)
        both_in_roi = np.array([roi[i] is not None and roi[j] is not None for i, j in zip(el_a, el_b)], bool)
        el_a, el_b = el_a[both_in_roi], el_b[both_in_roi]
        pair_df = pd.DataFrame(epochs[:, el_a, el_b].T, columns=[ep[0] for ep in fc.EPOCHS])
        pair_df["roi"] = ["|".join(sorted((roi[i], roi[j]))) for i, j in zip(el_a, el_b)]
        pair_df = pair_df.groupby("roi").mean().stack().rename("sync_diff").reset_index()
        rows.append(pair_df.rename(columns={"level_1": "epoch_ms"}).assign(sub=str(mat["sid"][0])))
        xyz_rows += [(r, lb, *el_xyz) for r, lb, el_xyz in zip(roi, lobe, xyz)
                     if r is not None and np.isfinite(el_xyz).all()]
    table = pd.concat(rows).groupby(["sub", "roi", "epoch_ms"], as_index=False)["sync_diff"].mean()
    centroids = (pd.DataFrame(xyz_rows, columns=["roi", "lobe", "x", "y", "z"])
                   .groupby("roi").agg(lobe=("lobe", "first"), x=("x", "mean"), y=("y", "mean"), z=("z", "mean")))
    return table, centroids


def hubs(etbl: pd.DataFrame, relative: bool = False) -> pd.DataFrame:
    """Per subject x epoch, a region's mean change over its connections (pairs with >=
    MIN_SUBJECTS_PAIR subjects); relative: minus the mean change over all connections not
    involving it. t vs 0 across subjects, Holm over regions x epochs."""
    n_pair = etbl.groupby("roi")["sub"].nunique()
    tested = etbl[etbl["roi"].isin(n_pair.index[n_pair >= fc.MIN_SUBJECTS_PAIR])]
    ends = tested["roi"].str.split("|", expand=True)
    per_region = []
    for region in sorted(set(ends[0]) | set(ends[1])):
        involves = (ends[0] == region) | (ends[1] == region)
        change = tested[involves].groupby(["sub", "epoch_ms"])["sync_diff"].mean()
        if relative:
            change = change - tested[~involves].groupby(["sub", "epoch_ms"])["sync_diff"].mean()
        per_region.append(change.dropna().reset_index().assign(roi=region))
    return fc.bin_stats(pd.concat(per_region), "epoch_ms", "sync_diff", fdr="holm")


def network_csvs(save_root, band, metric, path, lobe_of, n_sessions, tag) -> pd.DataFrame:
    """Write <path>_stats / _centroids / _hubs.csv for one row of the network figure;
    returns the relative hubs (written to <path>_hubs_relative.csv)."""
    etbl, centroids = epoch_table(save_root, band, metric, lobe_of, n_sessions)
    fc.bin_stats(etbl, "epoch_ms", "sync_diff", min_subjects=fc.MIN_SUBJECTS_PAIR).to_csv(
        fc.table_path(f"{path}_stats.csv"), index=False)
    centroids.to_csv(fc.table_path(f"{path}_centroids.csv"))
    hub = hubs(etbl)
    hub.to_csv(fc.table_path(f"{path}_hubs.csv"), index=False)
    print(f"[epochs {tag}] {int(hub['t'].notna().sum() / len(fc.EPOCHS))} regions tested, "
          f"{int((hub['q'] < 0.05).sum())} hub x epoch cells at Holm p < .05")
    rel = hubs(etbl, relative=True)
    rel.to_csv(fc.table_path(f"{path}_hubs_relative.csv"), index=False)
    print(f"[epochs {tag} relative] {int((rel['q'] < 0.05).sum())} cells at Holm p < .05")
    return rel


def relative_figure(rel: dict, stem: str) -> None:
    """Supplement: relative hubs, ROI x epoch t per band (one shared scale), Holm cells outlined."""
    import matplotlib.pyplot as plt
    from plot_spectrum import draw
    rows = [f"{h}-{lobe}" for lobe in fc.LOBES for h in "LR"]
    starts = [s for s, _ in fc.EPOCHS]
    mats = {b: tuple(stats.pivot(index="roi", columns="epoch_ms", values=c).reindex(index=rows, columns=starts)
                     .to_numpy(float) for c in ("t", "q")) for b, stats in rel.items()}
    vmax = max(float(np.nanmax(np.abs(tmap))) for tmap, _ in mats.values()) or 1.0
    fig, axes = plt.subplots(1, len(mats), figsize=(5.2 * len(mats), 5.2), sharey=True)
    for ax, (band, (tmap, q)) in zip(np.atleast_1d(axes), mats.items()):
        im = draw(ax, tmap, q, [fc.pretty_roi(roi) for roi in rows], [r.split("-", 1)[1] for r in rows],
                  [f"{s:.0f}" if k % 2 == 0 else "" for k, s in enumerate(starts)], v=vmax)
        ax.set_title(f"{fc.band_label(band)} {fc.METRIC_LABELS[fc.RUN_METRIC[band]]}", fontsize=13)
        ax.set_xlabel("Epoch start (ms)", fontsize=13)
    fig.colorbar(im, ax=axes, shrink=0.8).set_label(f"t, region − rest of network ({fc.contrast(BEH)['delta_label']})", fontsize=12)
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {stem}.png")


def timing_figure(save_root: str, lobe_of: dict, n_sessions, stem: str) -> None:
    """Fig. 3C: per region pair (>= MIN_SUBJECTS_PAIR subjects) and 200 ms epoch ending within the word-on window, the
    high-gamma AEC-c change (epoch - word off) across subjects: t map, BH over pairs x epochs (q < .05 outlined), rows
    ordered by the epoch of the pair's largest t."""
    import matplotlib.pyplot as plt
    from plot_spectrum import outline
    etbl, _ = epoch_table(save_root, "high_gamma", "aec_c", lobe_of, n_sessions)
    starts = [s for s, e in fc.EPOCHS if e <= fc.PREPOST_SPEC[BEH]["post_win"][1]]
    stats = fc.bin_stats(etbl[etbl["epoch_ms"].isin(starts)], "epoch_ms", "sync_diff", min_subjects=fc.MIN_SUBJECTS_PAIR)
    stats.to_csv(fc.table_path(f"{stem}.csv"), index=False)
    t, q = (stats.pivot(index="roi", columns="epoch_ms", values=c).dropna(how="all") for c in ("t", "q"))
    order = t.assign(peak=t.idxmax(axis=1), top=t.max(axis=1)).sort_values(["peak", "top"], ascending=[True, False]).index
    t, q = t.loc[order], q.loc[order]
    v = float(np.nanmax(np.abs(t.to_numpy())))
    fig, ax = plt.subplots(figsize=(4.2, 0.22 * len(t) + 1.2), layout="constrained")
    im = ax.imshow(t.to_numpy(float), cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    outline(ax, (q < 0.05).to_numpy())
    ax.set_xticks(range(len(starts)), [f"{s:.0f}-{s + 200:.0f}" for s in starts])
    ax.set_yticks(range(len(t)), [" – ".join(fc.pretty_roi(r) for r in pair.split("|")) for pair in t.index])
    ax.set_xlabel("Epoch (ms from word onset)")
    fig.colorbar(im, ax=ax, shrink=0.5).set_label("t, AEC-c change (word on − word off)")
    fig.savefig(f"{stem}.png", dpi=300); plt.close(fig)
    print(f"[sync timing] {len(t)} region pairs, {int((q < 0.05).any(axis=1).sum())} with a q < .05 epoch -> {stem}.png")


def main() -> None:
    args, save_root = fc.plot_args(__doc__, join("figures", "burke_roi_synchrony"),
                                   **{"--timing": dict(action="store_true", help="only the proposal's Fig. 3C")})
    lobe_of = fc.load_burke_maps()
    if args.timing:
        os.makedirs(args.out_dir, exist_ok=True)
        return timing_figure(save_root, lobe_of, args.n_sessions, join(args.out_dir, "sync_timing"))
    con = fc.contrast(BEH)
    os.makedirs(args.out_dir, exist_ok=True)
    stem = f"roi_synchrony_epochs_{BEH}_{{band}}_{{metric}}"
    rel = {}
    for band in BANDS:
        metric = fc.RUN_METRIC[band]
        rel[band] = network_csvs(save_root, band, metric, join(args.out_dir, stem.format(band=band, metric=metric)),
                                 lobe_of, args.n_sessions, f"roi_{band}")
    relative_figure(rel, join(args.out_dir, f"roi_synchrony_epochs_{BEH}_relative"))
    fc.epoch_network_figure(args.out_dir, stem, f"{{metric}} ({con['delta_label']})",   # paper: alpha only, windows in two rows
                            only=("alpha",), ncols=5, tag="_alpha")


if __name__ == "__main__":
    main()
