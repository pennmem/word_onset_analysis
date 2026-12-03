"""plot_timing.py -- high-gamma waveforms and condition contrasts (proposal Figs. 1C, 3A-C, 4A-B, 5A, S2-S3).

Events and units as plot_variance_structure.py (event_mask; power in Cohen's d units: minus the session's mean ISI
power, over the pooled SD). Per responsive electrode (plot_latency.responsive), the average curve of each condition
of each split (SPLITS); mean +/- SEM across subjects per lobe (or subregion). Latency: cross-correlation
(xcorr_latency); a latency difference between two conditions = lag of one condition's average curve against the
other's.

    python plot_timing.py [--from-pkl] [--seeds N]   (--seeds 200: 3A, 3B, 3C on 200 random electrode halves)
-> figures/timing/*.png, results/timing/*.csv, curves.pkl
"""
from __future__ import annotations

import os
import re
from os.path import join, dirname

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import fc_comparison_functions as fc
from compute import power_dir
from plot_latency import PEAK_WIN_MS, half_max, response, responsive
from plot_variance_structure import (CONTRASTS, ENGLISH_SHARE, SME_MEASURES, electrode_templates, event_mask, pooled_sd,
                                      power_response, session_events, word_norms, xcorr_latency)

# split -> (conditions, period): events split per session; period "pre" = the ISI window (its end),
# "post" = after word onset, "both" = the two joined
#   isi: session median ISI; isi_q: ISI quartiles (occipital); region: subregion, all events
#   Each region's responsive electrodes are split into two random halves (seed 0), so no electrode sorts its own events:
#   occ_lat: session median of the event's latency at occipital half 0; curves of every other electrode (occipital
#     half 1 = the benchmark)
#   held_lat: session median of the event's latency at the other half of the electrode's region
#   held_pow: session median of the event's peak (PEAK_WIN_MS) of the other half's average curve (3B)
#   shared / shared_resp: session median of the event's power at the electrode's region on other leads, at
#     non-responsive / responsive electrodes (every electrode with a region; 1C)
#   length, frequency: session median of the word's letters / SUBTLEX-US frequency, English sessions (5A)
SPLITS = {"isi": ("both",), "isi_q": ("pre",), "occ_lat": ("post",), "held_lat": ("post",), "held_pow": ("post",),
          "shared": ("both",), "shared_resp": ("both",),
          "region": ("post",), "length": ("post",), "frequency": ("post",)}
WORD_SPLITS = {"length": ("long", "short"), "frequency": ("rare", "frequent")}   # 5A: a - b
SEED_SPLITS = {"held_lat": ("late", "early"), "held_pow": ("large", "small"), "occ_lat": ("late", "early")}   # 3A, 3B, 3C: a - b
# FR1 / catFR1 design 750-1000 ms (+ screen timing); sessions with > 15% of ISIs beyond are the 800-1200 ms design ("wide")
ISI_DESIGN_MS, WIDE_SHARE = 1040, 0.15
# waveform figures: name, split, lobes (one panel each), conditions (None: subregions with >= MIN_SUBJECTS_ROI
# subjects), period, x shifted by the condition's mean ISI (one per panel), legend title
# name, split, panels' regions, conditions, period, x shift per panel, legend title, printed width in the proposal (in)
WAVES = [("wait_waveform_occipital", "isi", ["occipital"], ("long", "short"), "both", (False,), "ISI", 3.25),    # 4A
         ("offset_alignment", "isi_q", ["occipital"] * 2, ("0", "1", "2", "3"), "pre", (False, True), "ISI", 5.5),    # S3
         ("latency_range_waveforms", "held_lat", fc.LOBES, ("early", "late"), "post", (False,) * 6, "Latency", 6.5),    # 3A
         ("subregion_waveforms", "region", fc.LOBES, None, "post", (False,) * 6, "Subjects", 6.5),                     # S2
         ("shared_waveforms", "shared", fc.LOBES, ("strong", "weak"), "both", (False,) * 6, "Rest of region", 6.5)]   # 1C
YLAB = "High-gamma power\n(Cohen's d units)"


def quartiles(v: np.ndarray) -> dict:
    quartile = pd.qcut(v, 4, labels=False, duplicates="drop")   # NaN events stay out
    return {str(k): quartile == k for k in range(4)}


def halves(v: np.ndarray, names: tuple[str, str] = ("early", "late")) -> dict:
    return {names[0]: v < np.nanmedian(v), names[1]: v > np.nanmedian(v)}


def collect(save_root: str, seeds: int = 1) -> tuple[pd.DataFrame, dict, np.ndarray, dict]:
    """One row per electrode x split x condition: average curve, mean power, mean ISI; the electrode's mean latency.
    Also the ISI before every event and each session's median ISI (ISI histogram). Seeds 1.. redraw the electrode halves
    (SEED_SPLITS); their curves are only summed per electrode x split x condition (`seed_sums`: (seeds, T) sum, (seeds,)
    sessions), which keeps 200 seeds in ~1 GB."""
    lobe_of, rows, isis, medians, seed_sums = fc.load_burke_maps(), [], [], [], {}
    templates = electrode_templates(save_root)   # one per electrode, over its sessions
    rngs = [np.random.default_rng(s) for s in range(seeds)]
    alpha_dir = power_dir(save_root, "word_on", "alpha")
    for f in tqdm(fc.session_files(power_dir(save_root, "word_on", "high_gamma"), "_power.pkl", None), desc="sessions"):
        p = fc.load_pickle(str(f)); events = session_events(p)
        if events is None or not (alpha_dir / f.name).exists():
            continue
        in_task, kept = event_mask(events, p, fc.load_pickle(str(alpha_dir / f.name)))
        usable = in_task[:, None] & kept
        sd = pooled_sd(np.asarray(p["trial_pow_hi"], float), np.asarray(p["trial_pow_lo"], float))
        x, t = response(p); x = np.where(usable[..., None], x / sd[:, None], np.nan)
        x_pre = np.asarray(p["env_lo"], float); x_pre = np.where(usable[..., None], (x_pre - np.nanmean(x_pre, axis=(0, 2))[:, None]) / sd[:, None], np.nan)
        power = np.where(usable, power_response(p), np.nan)
        isi = np.where(in_task, np.asarray(p["blank_ms_hi"], float), np.nan)
        isis.append(isi[np.isfinite(isi)]); medians.append(np.nanmedian(isi))
        wide = np.mean(isi[np.isfinite(isi)] > ISI_DESIGN_MS) > WIDE_SHARE
        lobe = np.array([r.split("-", 1)[1] if r else None for r in fc.roi_of_reg_full(p["reg_full"], lobe_of)], dtype=object)
        resp = responsive(p) & (lobe != None)  # noqa: E711
        lead = np.array([re.match(r"[A-Za-z']*", str(lb)).group() for lb in p["labels"]])   # strip / shaft
        latency = np.full(usable.shape, np.nan)
        for c in np.flatnonzero(resp):
            latency[usable[:, c], c] = xcorr_latency(x[usable[:, c], c], t, tmp=templates.get(f"{p['sid'][0]}|{p['labels'][c]}"))[0]
        half = np.zeros((seeds, len(resp)), int)
        for s, rng in enumerate(rngs):
            for lb in sorted(set(lobe[resp])):   # sorted: set order changes between runs (string hashing)
                half[s, rng.permutation(np.flatnonzero(resp & (lobe == lb)))[1::2]] = 1
        occ = resp & (lobe == "occipital") & (half == 0)   # seeds x electrodes
        occ_masks = [halves(np.nanmean(latency[:, o], 1)) if o.any() else None for o in occ]
        masks = {"isi": {"long": isi > np.nanmedian(isi), "short": isi < np.nanmedian(isi)}}
        if np.isfinite(isi).sum() >= 40:
            masks["isi_q"] = quartiles(isi)
        norms = word_norms(events["item_name"] if "item_name" in events else events["item"]).reindex(
            (events["item_name"] if "item_name" in events else events["item"]).to_numpy())
        if norms["frequency"].notna().mean() >= ENGLISH_SHARE:
            for k, (a, b) in WORD_SPLITS.items():
                v = np.where(in_task, norms[k].to_numpy(float), np.nan)
                masks[k] = dict(zip((b, a) if k == "length" else (a, b), halves(v).values()))   # below, above the median
        in_win = (t >= PEAK_WIN_MS[0]) & (t < PEAK_WIN_MS[1])
        for c in np.flatnonzero(lobe != None):  # noqa: E711
            region = str(p["reg_full"][c]); region = region[2:] if region[:2] in ("L ", "R ") else region
            rest = (lobe == lobe[c]) & (lead != lead[c])
            for s in range(seeds if resp[c] else 1):
                el_masks = ({**masks, "region": {region: in_task}} if resp[c] else {}) if s == 0 else {}
                if s == 0 and rest.any():
                    el_masks["shared_resp" if resp[c] else "shared"] = halves(np.nanmean(power[:, rest], 1), ("weak", "strong"))
                if resp[c] and occ_masks[s] is not None and not occ[s, c]:   # occ_lat: not its own sorters
                    el_masks["occ_lat"] = occ_masks[s]
                held = resp & (lobe == lobe[c]) & (half[s] != half[s, c]) & resp[c]   # responsive electrodes only
                if held.any():
                    el_masks["held_lat"] = halves(np.nanmean(latency[:, held], 1))
                    el_masks["held_pow"] = halves(np.nanmax(np.nanmean(x[:, held][..., in_win], 1), -1), ("small", "large"))
                for split, cond_masks in el_masks.items():
                    if split == "isi_q" and lobe[c] != "occipital":
                        continue
                    for cond, mask in cond_masks.items():
                        if (mask & usable[:, c]).sum() < 5:
                            continue
                        post = np.nanmean(x[mask, c], 0)
                        if s > 0:
                            total, n = seed_sums.setdefault((f"{p['sid'][0]}|{p['labels'][c]}", lobe[c], split, cond),
                                                            (np.zeros((seeds, len(post)), np.float32), np.zeros(seeds, int)))
                            total[s] += post; n[s] += 1
                            continue
                        curve = {"pre": np.nanmean(x_pre[mask, c], 0), "post": post}
                        curve = {"both": np.r_[curve["pre"], post], **curve}[SPLITS[split][0]]
                        rows.append({"sub": str(p["sid"][0]), "el": f"{p['sid'][0]}|{p['labels'][c]}", "lobe": lobe[c],
                                     "split": split, "cond": cond, "isi": np.nanmean(isi[mask]), "wide": wide, "curve": curve,
                                     "power": np.nanmean(power[mask, c]), "el_lat": np.nanmean(latency[:, c]),
                                     "cond_lat": np.nanmean(latency[mask, c]), "seed": s})
    t_pre = p["env_lo_t0_ms"] + p["env_step_ms"] * (np.arange(x_pre.shape[-1]) + 0.5)
    return (pd.DataFrame(rows), {"pre": t_pre, "post": t, "both": np.r_[t_pre, t]}, (np.concatenate(isis), np.array(medians)),
            seed_sums)


def contrast(d: pd.DataFrame, split: str, a, b, col: str, t: np.ndarray | None = None) -> pd.DataFrame:
    """a - b per electrode -> mean per subject x lobe (roi_stats table). col "lat": lag of a's average curve against
    b's (b as the template; the electrode's overall average would contain a and pull the lag toward 0)."""
    rows, idx = d[d["split"] == split], ["sub", "lobe", "el"]
    if col == "lat":
        wide = rows.pivot_table(index=idx, columns="cond", values="curve", aggfunc=lambda c: np.stack(list(c)).mean(0)).dropna()
        diff = pd.Series([xcorr_latency(el[a][-len(t):][None], t, tmp=el[b][-len(t):])[0][0] - half_max(el[b][-len(t):], t)[0]
                          for _, el in wide.iterrows()], index=wide.index)
    else:
        wide = rows.pivot_table(index=idx, columns="cond", values=col); diff = wide[a] - wide[b]
    return diff.dropna().groupby(["sub", "lobe"]).mean().reset_index(name=col).assign(roi=lambda df: "B-" + df["lobe"])


def main() -> None:
    args, save_root = fc.plot_args(__doc__, join("figures", "timing"), **{
        "--from-pkl": dict(action="store_true", help="reuse curves.pkl instead of reading the pickles"),
        "--seeds": dict(type=int, default=1, help="random electrode halves for 3A, 3B, 3C; seed 0 is plotted, all -> "
                                                  "held_out_seeds.csv, mean over seeds -> held_out_seed_mean.csv")})
    out = args.out_dir; os.makedirs(out, exist_ok=True)
    tab_dir = dirname(fc.table_path(join(out, "x")))
    if args.from_pkl:
        d, times, (isi, medians) = pd.read_pickle(join(tab_dir, "curves.pkl"))
    else:
        d, times, (isi, medians), seed_sums = collect(save_root, args.seeds)
        if args.seeds > 1:   # how much 3A / 3B / 3C depend on the random halves
            lags = []
            for s in range(args.seeds):   # seed 0 from its rows, the others from the summed curves (same per-electrode mean)
                rows = d if s == 0 else pd.DataFrame(
                    [{"sub": el.split("|")[0], "lobe": lb, "el": el, "split": split, "cond": cond, "curve": total[s] / n[s]}
                     for (el, lb, split, cond), (total, n) in seed_sums.items() if n[s]])
                lags += [contrast(rows, split, *ab, "lat", times["post"]).assign(seed=s, split=split) for split, ab in SEED_SPLITS.items()]
            lags = pd.concat(lags, ignore_index=True)
            seed_stats = pd.concat([fc.roi_stats(g, "lat").assign(seed=s, split=split)
                                    for (s, split), g in lags.groupby(["seed", "split"])], ignore_index=True)
            seed_stats.to_csv(join(tab_dir, "held_out_seeds.csv"), index=False)
            pd.concat([fc.roi_stats(g.groupby(["sub", "lobe", "roi"], as_index=False)["lat"].mean(), "lat").assign(split=split)
                       for split, g in lags.groupby("split")], ignore_index=True).to_csv(join(tab_dir, "held_out_seed_mean.csv"), index=False)
            print(seed_stats.groupby(["split", "roi"]).agg(median=("mean", "median"), lo=("mean", lambda v: v.quantile(0.025)),
                                                           hi=("mean", lambda v: v.quantile(0.975)), sig=("q", lambda q: (q < 0.05).mean())).round(2).to_string())
        pd.to_pickle((d, times, (isi, medians)), join(tab_dir, "curves.pkl"))
    subj_curves = d.groupby(["split", "lobe", "cond", "sub"]).agg(
        curve=("curve", lambda c: np.stack(c.to_list()).mean(0)), isi=("isi", "mean"), cond_lat=("cond_lat", "mean"))

    for name, split, lobes, conds, period, shifts, title, print_width in WAVES:
        grid = len(lobes) > 2
        fig, axes = plt.subplots(2 if grid else 1, 3 if grid else len(lobes), figsize=(11, 4.6) if grid else (5.5 * len(lobes), 3.8),
                                 sharey=True, layout="constrained", squeeze=False)
        fs = 15 if grid else 12
        for ax, lb, shift in zip(axes.ravel(), lobes, shifts):
            lobe_curves = subj_curves.loc[(split, lb)]
            n_subjects = lobe_curves.index.to_frame(index=False).groupby("cond")["sub"].nunique().sort_values(ascending=False)
            shown = conds or list(n_subjects[n_subjects >= fc.MIN_SUBJECTS_ROI].index)
            colors = (plt.cm.viridis(np.linspace(0.1, 0.85, 4)) if split == "isi_q" else plt.cm.Dark2(range(8))
                    if split == "region" else ("C3", "C0") if split == "isi" else ("C2", "C1"))
            for k, color in zip(shown, colors):
                curves, mean_isi = np.stack(lobe_curves.loc[k, "curve"].to_list()), lobe_curves.loc[k, "isi"].mean()
                mu, se = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(curves))
                x = times[period] + (mean_isi if shift else 0)
                ax.plot(x, mu, color=color, lw=1.6, label=f"{mean_isi:.0f} ms" if split == "isi_q" else
                        f"{k} ({lobe_curves.loc[k, 'cond_lat'].mean():.0f} ms)" if split == "held_lat" else
                        f"{k.removesuffix(' gyrus').removesuffix(' cortex').removesuffix(' lobule')} ({len(curves)})")
                ax.fill_between(x, mu - se, mu + se, color=color, alpha=0.2, lw=0)
            ax.axhline(0, color="0.5", lw=0.6)
            if period != "pre":
                ax.axvline(0, color="0.5", lw=0.8, ls="--")
            if period == "both":
                ax.axvspan(-100, 0, color="w", zorder=3)
            if period != "pre":
                ax.set_xlim(-700 if period == "both" else 0, PEAK_WIN_MS[1])   # the analysed word-on window
            nsub = lobe_curves.index.get_level_values("sub").nunique()
            if split != "isi_q":   # S3: one region, titled once below
                ax.set_title(f"{lb.capitalize()} ({nsub} subjects)" if split == "held_lat" else lb.capitalize(),
                             color=fc.LOBE_COLORS[lb], fontsize=fs + 2)
            ax.set_xlabel(("Time since the previous word's offset (ms)" if shift else "Time to the next word's onset (ms)"
                           if period == "pre" else "Time from word onset (ms)") if ax in axes[-1] else "", fontsize=fs)
            ax.tick_params(labelsize=fs - 2); ax.spines[["top", "right"]].set_visible(False)
            if split in ("held_lat", "region"):   # conditions (mean latency, subregions) differ per region
                legend_fs = 7 * fig.get_figwidth() / print_width   # final printed size, so the legend is placed at it
                ax.legend(frameon=False, fontsize=legend_fs, title=title if split == "held_lat" else None,
                          title_fontsize=legend_fs, loc="upper right", borderaxespad=0.2)
        for ax in axes[:, 0]:
            ax.set_ylabel(YLAB, fontsize=fs)
        if split == "region":   # headroom above the curves for the subregion legends (shared y)
            axes[0, 0].set_ylim(top=3.0)
        if split == "isi_q":
            fig.suptitle(f"Occipital ({nsub} subjects)", color=fc.LOBE_COLORS["occipital"], fontsize=fs + 2)
        if split not in ("held_lat", "region"):
            axes[0, -1].legend(frameon=False, fontsize=fs - 3, title=title, title_fontsize=fs - 3,
                               loc="upper right" if split == "isi_q" else "best")
        fc.legible(fig, print_width)
        fig.savefig(join(out, f"{name}.png"), dpi=200); plt.close(fig)

    # 3C: lag of each lobe's late vs early average curve (late - early occipital events) against the lobe's mean latency
    shift_stats = fc.roi_stats(contrast(d, "occ_lat", "late", "early", "lat", times["post"]), "lat")
    shift_stats.to_csv(join(tab_dir, "propagation_shift_stats.csv"), index=False)
    held_stats = fc.roi_stats(contrast(d, "held_lat", "late", "early", "lat", times["post"]), "lat")   # 3A: within a region
    held_stats.to_csv(join(tab_dir, "held_out_lag_stats.csv"), index=False)
    print("held-out lag"); print(held_stats[["roi", "n_subjects", "mean", "sem", "q"]].round(1).to_string())
    lag = shift_stats.assign(lobe=shift_stats["roi"].str[2:]).set_index("lobe")
    latency = (d[d["split"] == "occ_lat"].groupby(["sub", "lobe", "el"])["el_lat"].first().groupby(["sub", "lobe"]).mean()
               .groupby("lobe").agg(["mean", "sem"]))   # electrodes' mean cross-correlation latency over events
    print(latency.round(1).to_string())
    fig, ax = plt.subplots(figsize=(5.6, 3.4), layout="constrained")
    occ_color = fc.LOBE_COLORS["occipital"]   # the split's own region (the benchmark): lines + SEM bands
    ax.axhline(lag.loc["occipital", "mean"], color=occ_color, lw=1.2, label="Occipital")
    ax.axhspan(*(lag.loc["occipital", "mean"] + np.array([-1, 1]) * lag.loc["occipital", "sem"]), color=occ_color, alpha=0.2, lw=0)
    ax.axvline(latency.loc["occipital", "mean"], color=occ_color, lw=1.2)
    ax.axvspan(*(latency.loc["occipital", "mean"] + np.array([-1, 1]) * latency.loc["occipital", "sem"]), color=occ_color, alpha=0.2, lw=0)
    for lobe in [lb for lb in fc.LOBES if lb != "occipital"]:
        ax.errorbar(latency.loc[lobe, "mean"], lag.loc[lobe, "mean"], xerr=latency.loc[lobe, "sem"], yerr=lag.loc[lobe, "sem"],
                    fmt="o", ms=6, color=fc.LOBE_COLORS[lobe], label=f"{lobe.capitalize()} {fc.stars(float(lag.loc[lobe, 'q'])) or ('n.s.' if np.isfinite(lag.loc[lobe, 'q']) else '')}")
    ax.axhline(0, color="0.5", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Region's mean latency (ms)"); ax.set_ylabel("Lag of late behind early events (ms)")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fc.legible(fig, 6.5 * 0.55)   # printed width in the proposal (in), as every proposal figure
    fig.savefig(join(out, "propagation_shift.png"), dpi=200); plt.close(fig)
    # 4B: long - short ISI, power and latency, per electrode
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), layout="constrained")
    for ax, measure, label, ylabel in ((axes[0], "power", "Power", "Long − short ISI\n(Cohen's d units)"),
                                       (axes[1], "lat", "Latency", "Long − short ISI (ms)")):
        isi_stats = fc.roi_stats(contrast(d, "isi", "long", "short", measure, times["post"]), measure)
        isi_stats.to_csv(join(tab_dir, f"isi_{measure}_stats.csv"), index=False)
        fc.roi_dot_panel(ax, {label: isi_stats}, ylabel); ax.get_legend().remove()
        print(isi_stats[["roi", "n_subjects", "mean", "sem", "q"]].round(3).to_string())
    fc.legible(fig, 6.5 * 0.48)
    fig.savefig(join(out, "isi_power_latency.png"), dpi=200); plt.close(fig)
    # 5A: long - short and rare - frequent words (English sessions), power and latency, as 4B
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), layout="constrained")
    for ax, measure, ylabel in ((axes[0], "power", SME_MEASURES["event_power"]), (axes[1], "lat", SME_MEASURES["latency"])):
        word_stats = {k: fc.roi_stats(contrast(d, k, a, b, measure, times["post"]), measure) for k, (a, b) in WORD_SPLITS.items()}
        for k, stats in word_stats.items():
            stats.to_csv(join(tab_dir, f"word_{k}_{measure}_stats.csv"), index=False)
            print(k, measure); print(stats[["roi", "n_subjects", "mean", "sem", "q"]].round(3).to_string())
        fc.roi_dot_panel(ax, {CONTRASTS[k]: stats for k, stats in word_stats.items()}, ylabel); ax.get_legend().remove()
    fc.legible(fig, 6.5)   # printed width in the proposal (in)
    fig.savefig(join(out, "word_contrasts.png"), dpi=200); plt.close(fig)
    for design, wide in (("standard", False), ("wide", True)):   # ISI check: is either design driving 4B?
        for measure in ("power", "lat"):
            design_stats = fc.roi_stats(contrast(d[d["wide"] == wide], "isi", "long", "short", measure, times["post"]), measure)
            design_stats.to_csv(join(tab_dir, f"isi_{measure}_{design}_stats.csv"), index=False)
            print(design, measure); print(design_stats[["roi", "n_subjects", "mean", "sem", "q"]].round(3).to_string())
        print(d[(d["wide"] == wide) & (d["split"] == "isi")].groupby("cond")["isi"].mean().round(0).to_string())
    print(shift_stats[["roi", "n_subjects", "mean", "sem", "q"]].round(1).to_string())
    print(d[d["split"] == "occ_lat"].groupby(["split", "cond"])["isi"].mean().round(0).to_string())

    # ISI before each event; bins of one 60 Hz screen frame (word timing is frame-locked, finer bins alias)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    lo, hi = np.percentile(isi, [0.1, 99.9])   # a few pauses of several seconds would stretch the axis
    ax.hist(isi[(isi >= lo) & (isi <= hi)], bins=np.arange(lo, hi + 1000 / 60, 1000 / 60), color="0.6", edgecolor="white", lw=0.3)
    lo95, hi95 = np.percentile(medians, [2.5, 97.5])
    ax.axvspan(lo95, hi95, color="tab:red", alpha=0.25, lw=0, zorder=3, label=f"95% of session\nmedians ({lo95:.0f}–{hi95:.0f} ms)")
    ax.axvline(np.median(isi), color="tab:red", ls="--", lw=1, zorder=4, label=f"overall median ({np.median(isi):.0f} ms)")
    ax.set_xlabel("ISI before the event (ms)", fontsize=12); ax.set_ylabel("Events", fontsize=12)
    ax.legend(frameon=False, fontsize=10); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(join(out, "isi_hist.png"), dpi=300); plt.close(fig)

    # 3B: large - small events (peak of the other half's average curve): lag of the average curves, as 3A
    held_pow = {m: fc.roi_stats(contrast(d, "held_pow", "large", "small", m, times["post"]), m) for m in ("power", "lat")}
    held_pow["lat"].to_csv(join(tab_dir, "power_latency_stats.csv"), index=False)
    for m, stats in held_pow.items():   # power: the sort carries over to the plotted electrodes
        print("held-out power split", m); print(stats[["roi", "n_subjects", "mean", "sem", "q"]].round(3).to_string())
    fig, ax = plt.subplots(figsize=(3.4, 3.4), layout="constrained")
    fc.roi_dot_panel(ax, {"Latency": held_pow["lat"]}, "Large − small events (ms)"); ax.get_legend().remove()
    fc.legible(fig, 6.5 * 0.4 * 0.85)
    fig.savefig(join(out, "power_latency.png"), dpi=200); plt.close(fig)
    # 1C: strong - weak events of the rest of the region (other leads), at non-responsive and responsive electrodes
    shared = pd.concat([fc.roi_stats(contrast(d, split, "strong", "weak", "power"), "power").assign(electrodes=label)
                        for split, label in (("shared", "non-responsive"), ("shared_resp", "responsive"))], ignore_index=True)
    shared.to_csv(join(tab_dir, "shared_power_stats.csv"), index=False)
    print("1C strong - weak"); print(shared[["electrodes", "roi", "n_subjects", "mean", "sem", "q"]].round(3).to_string())


if __name__ == "__main__":
    main()
