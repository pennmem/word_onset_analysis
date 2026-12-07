"""plot_timing.py -- high-gamma waveforms and condition contrasts (proposal Figs. 1A-B, 3A-B, 4A-C, S2-S5).

Events and units as plot_variance_structure.py (event_mask; power in Cohen's d units: minus the session's mean ISI
power, over the pooled SD). Per responsive electrode (plot_latency.responsive), the average curve of each condition
of each split (SPLITS); mean +/- SEM across subjects per lobe (or subregion). Latency: cross-correlation
(xcorr_latency); a latency difference between two conditions = lag of one condition's average curve against the
other's. Event-by-event connectivity between two responsive electrodes of different regions (3C): r across time of
the two electrodes' curves of the same event minus that of different events (Pinheiro-Chagas et al. 2024 shuffled the
trial order; here the exact mean over all pairs of different events). State before the word (4C): per responsive
electrode and session, the partial r of the event's power with the late-ISI power before it (STATE_MS, after the previous
word's offset tail, S4), the previous word's power (same list) partialled out, and vice versa; serial-position means
removed. Waveforms (4D): events split at the session median of late-ISI power at the other half of the
electrode's region, the word's curve and its previous word's (STATE_LOBES).

    python plot_timing.py [--from-pkl] [--seeds N]   (--seeds 200: the held-out splits on 200 random electrode halves)
-> figures/timing/*.png, results/timing/*.csv, curves.pkl
"""
from __future__ import annotations

import os
from itertools import combinations
from os.path import join, dirname

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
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
#   prev_lat: list median of that latency on the previous word of the list (does an event's delay persist? text only)
#   length, frequency: session median of the word's letters / SUBTLEX-US frequency, English sessions (S5)
#   state: session median of the event's late-ISI power (STATE_MS) at the other half of the electrode's region (4C);
#     state_prev: the previous word (same list) of those events
SPLITS = {"isi": ("both",), "isi_q": ("pre",), "occ_lat": ("post",), "held_lat": ("post",),
          "prev_lat": ("post",), "region": ("post",), "length": ("post",), "frequency": ("post",),
          "state": ("both",), "state_prev": ("post",)}
WORD_SPLITS = {"length": ("long", "short"), "frequency": ("rare", "frequent")}   # S5: a - b
SEED_SPLITS = {"held_lat": ("late", "early"), "occ_lat": ("late", "early"),   # S3, 3A: a - b
               "prev_lat": ("late", "early")}
# FR1 / catFR1 design 750-1000 ms (+ screen timing); sessions with > 15% of ISIs beyond are the 800-1200 ms design ("wide")
ISI_DESIGN_MS, WIDE_SHARE = 1040, 0.15
# waveform figures: name, split, lobes (one panel each), conditions (None: subregions with >= S2_MIN_SUBJECTS
# subjects), period, x shifted by the condition's mean ISI (one per panel), legend title
# name, split, panels' regions, conditions, period, x shift per panel, legend title, printed width in the proposal (in)
WAVES = [("wait_waveform_occipital", "isi", ["occipital"], ("long", "short"), "both", (False,), "ISI", 3.25),    # 4A
         ("offset_alignment", "isi_q", ["occipital"] * 2, ("0", "1", "2", "3"), "pre", (False, True), "ISI", 5.5),    # S4
         ("latency_range_waveforms", "held_lat", fc.LOBES, ("early", "late"), "post", (False,) * 6, "Latency", 6.5),    # S3
         ("subregion_waveforms", "region", fc.LOBES, None, "post", (False,) * 6, "Subjects", 6.5)]                     # S2
YLAB = "High-gamma power\n(Cohen's d units)"
S2_MIN_SUBJECTS = 20   # subregions drawn in S2 (descriptive; tests keep fc.MIN_SUBJECTS_ROI)
STATE_MS, MIN_STATE_EVENTS = (-300, -100), 20   # 4C: late ISI (ms to the word), events per electrode-session
STATE_LOBES = ("frontal",)   # 4D waveforms: the largest partial r (4C)
MIN_PAIR_EVENTS, DLAT_BIN_MS = 20, 25   # 3C: events per electrode pair, latency-difference bins


def connectivity(xa: np.ndarray, xb: np.ndarray, t: np.ndarray) -> float:
    """Two electrodes' curves (events, T) within PEAK_WIN_MS: mean r across time of the same event minus the exact mean
    r over all pairs of different events."""
    win = (t >= PEAK_WIN_MS[0]) & (t < PEAK_WIN_MS[1])
    z = lambda v: (v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-12)
    za, zb = z(xa[:, win]), z(xb[:, win]); n, w = za.shape
    same = (za * zb).sum()
    return same / (n * w) - (za.sum(0) @ zb.sum(0) - same) / (n * (n - 1) * w)


def quartiles(v: np.ndarray) -> dict:
    quartile = pd.qcut(v, 4, labels=False, duplicates="drop")   # NaN events stay out
    return {str(k): quartile == k for k in range(4)}


def halves(v: np.ndarray, names: tuple[str, str] = ("early", "late")) -> dict:
    return {names[0]: v < np.nanmedian(v), names[1]: v > np.nanmedian(v)}


def partial_r(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """r of a and b with c regressed out of both (all centred)."""
    residual = lambda v: v - c * (v @ c) / (c @ c)
    return np.corrcoef(residual(a), residual(b))[0, 1]


def previous_value(v: np.ndarray, events: pd.DataFrame, k: int = 1) -> np.ndarray:
    """v of the word k serial positions earlier in the same list (NaN where there is none)."""
    pos = pd.Series(np.arange(len(events)), index=pd.MultiIndex.from_arrays([events["trial"], events["serialpos"]]))
    i = pos[~pos.index.duplicated()].reindex(pd.MultiIndex.from_arrays([events["trial"], events["serialpos"] - k])).to_numpy()
    return np.where(np.isfinite(i), v[np.nan_to_num(i).astype(int)], np.nan)


def previous_in_list(v: np.ndarray, events: pd.DataFrame, k: int = 1) -> dict:
    """Halves of the events by v of the word k serial positions earlier in the same list, split at each list's median
    (drift across lists and sessions does not sort)."""
    prev = previous_value(v, events, k)
    median = pd.Series(prev).groupby(events["trial"].to_numpy()).transform("median").to_numpy()
    return {"early": prev < median, "late": prev > median}


def collect(save_root: str, seeds: int = 1) -> tuple[pd.DataFrame, dict, np.ndarray, dict]:
    """One row per electrode x split x condition: average curve, mean power, mean ISI; the electrode's mean latency.
    Also the ISI before every event and each session's median ISI (ISI histogram). Seeds 1.. redraw the electrode halves
    (SEED_SPLITS); their curves are only summed per electrode x split x condition (`seed_sums`: (seeds, T) sum, (seeds,)
    sessions), which keeps 200 seeds in ~1 GB."""
    lobe_of, rows, isis, medians, seed_sums, pairs, state = fc.load_burke_maps(), [], [], [], {}, [], []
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
        xyz, lead = fc.pair_xyz_lead(fc.dfrow_from_sid(p["sid"]))   # MNI centroid, strip / shaft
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
        el_lat = np.nanmean(latency, 0)
        for a, b in combinations(np.flatnonzero(resp), 2):   # 3C: electrodes of different regions on different leads
            a, b = (a, b) if el_lat[a] <= el_lat[b] else (b, a)   # a: the earlier electrode
            both = usable[:, a] & usable[:, b]
            if lobe[a] != lobe[b] and lead[a] != lead[b] and both.sum() >= MIN_PAIR_EVENTS:
                pairs.append({"sub": str(p["sid"][0]), "lobes": f"{lobe[a]}|{lobe[b]}", "dlat": el_lat[b] - el_lat[a],
                              "dist": np.linalg.norm(xyz[a] - xyz[b]), "r": connectivity(x[both, a], x[both, b], t)})
        t_pre = p["env_lo_t0_ms"] + p["env_step_ms"] * (np.arange(x_pre.shape[-1]) + 0.5)
        late_isi = np.nanmean(x_pre[..., (t_pre >= STATE_MS[0]) & (t_pre < STATE_MS[1])], -1)   # events x electrodes
        for c in np.flatnonzero(resp):   # 4C: power with late ISI | previous word's power, and vice versa
            v = pd.DataFrame({"y": power[:, c], "isi": late_isi[:, c], "prev": previous_value(power[:, c], events)})
            v = v.groupby(events["serialpos"].to_numpy()).transform(lambda col: col - col.mean()).dropna()
            if len(v) >= MIN_STATE_EVENTS:
                y, pre, prev = (v[k].to_numpy() - v[k].mean() for k in ("y", "isi", "prev"))
                state.append({"sub": str(p["sid"][0]), "el": f"{p['sid'][0]}|{p['labels'][c]}", "lobe": lobe[c],
                              "isi": partial_r(y, pre, prev), "prev": partial_r(y, prev, pre)})
        for c in np.flatnonzero(resp):
            region = str(p["reg_full"][c]); region = region[2:] if region[:2] in ("L ", "R ") else region
            for s in range(seeds):
                el_masks = {**masks, "region": {region: in_task}} if s == 0 else {}
                if occ_masks[s] is not None and not occ[s, c]:   # occ_lat: not its own sorters
                    el_masks["occ_lat"] = occ_masks[s]
                held = resp & (lobe == lobe[c]) & (half[s] != half[s, c])
                if held.any():
                    held_lat = np.nanmean(latency[:, held], 1)
                    el_masks["held_lat"] = halves(held_lat)
                    el_masks["prev_lat"] = previous_in_list(held_lat, events)
                    if s == 0:   # 4D waveforms: events by late-ISI power at the other half, and their previous words
                        el_masks["state"] = halves(np.nanmean(late_isi[:, held], 1), ("low", "high"))
                        el_masks["state_prev"] = {k: previous_value(m.astype(float), events, -1) == 1 for k, m in el_masks["state"].items()}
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
                                     "power": np.nanmean(power[mask, c]), "el_lat": el_lat[c],
                                     "cond_lat": np.nanmean(latency[mask, c]), "seed": s})
    return (pd.DataFrame(rows), {"pre": t_pre, "post": t, "both": np.r_[t_pre, t]}, (np.concatenate(isis), np.array(medians)),
            seed_sums, pd.DataFrame(pairs), pd.DataFrame(state))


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
        "--seeds": dict(type=int, default=1, help="random electrode halves (SEED_SPLITS); seed 0 is plotted, all -> "
                                                  "held_out_seeds.csv, mean over seeds -> held_out_seed_mean.csv")})
    out = args.out_dir; os.makedirs(out, exist_ok=True)
    tab_dir = dirname(fc.table_path(join(out, "x")))
    if args.from_pkl:
        d, times, (isi, medians) = pd.read_pickle(join(tab_dir, "curves.pkl"))
        pairs = pd.read_csv(join(tab_dir, "connectivity_pairs.csv"))
        state = pd.read_csv(join(tab_dir, "state_electrodes.csv"))
    else:
        d, times, (isi, medians), seed_sums, pairs, state = collect(save_root, args.seeds)
        pairs.to_csv(join(tab_dir, "connectivity_pairs.csv"), index=False)
        state.to_csv(join(tab_dir, "state_electrodes.csv"), index=False)
        if args.seeds > 1:   # how much the held-out splits depend on the random halves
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
        fig, axes = plt.subplots(2 if grid else 1, 3 if grid else len(lobes), figsize=(11, 6.4 if split == "region" else 4.6) if grid else (5.5 * len(lobes), 3.8),
                                 sharey=True, layout="constrained", squeeze=False)
        for ax, lb, shift in zip(axes.ravel(), lobes, shifts):
            lobe_curves = subj_curves.loc[(split, lb)]
            n_subjects = lobe_curves.index.to_frame(index=False).groupby("cond")["sub"].nunique().sort_values(ascending=False)
            shown = conds or list(n_subjects[n_subjects >= S2_MIN_SUBJECTS].index)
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
                ax.set_xlim(-700 if period == "both" else 0, 1000)
            nsub = lobe_curves.index.get_level_values("sub").nunique()
            if split != "isi_q":   # S4: one region, titled once below
                ax.set_title(f"{lb.capitalize()} ({nsub} subjects)" if split == "held_lat" else lb.capitalize(),
                             color=fc.LOBE_COLORS[lb])
            ax.set_xlabel(("Time since the previous word's offset (ms)" if shift else "Time to the next word's onset (ms)"
                           if period == "pre" else "Time from word onset (ms)") if ax in axes[-1] else "")
            if split in ("held_lat", "region"):   # conditions (mean latency, subregions) differ per region
                legend_fs = 7 * fig.get_figwidth() / print_width   # final printed size, so the legend is placed at it
                ax.legend(fontsize=legend_fs, title=title if split == "held_lat" else None,
                          title_fontsize=legend_fs, loc="upper right", borderaxespad=0.2)
        for ax in axes[:, 0]:
            ax.set_ylabel(YLAB)
        if split == "region":   # headroom above the curves for the subregion legends (shared y)
            axes[0, 0].set_ylim(top=3.0)
        if split == "isi_q":
            fig.suptitle(f"Occipital ({nsub} subjects)", color=fc.LOBE_COLORS["occipital"])
        if split not in ("held_lat", "region"):
            axes[0, -1].legend(title=title,
                               loc="upper right" if split == "isi_q" else "best")
        fc.legible(fig, print_width)
        fig.savefig(join(out, f"{name}.png")); plt.close(fig)

    # 3A: lag of each lobe's late vs early average curve (late - early occipital events) against the lobe's mean latency
    shift_stats = fc.roi_stats(contrast(d, "occ_lat", "late", "early", "lat", times["post"]), "lat")
    shift_stats.to_csv(join(tab_dir, "propagation_shift_stats.csv"), index=False)
    held_stats = fc.roi_stats(contrast(d, "held_lat", "late", "early", "lat", times["post"]), "lat")   # S3: within a region
    held_stats.to_csv(join(tab_dir, "held_out_lag_stats.csv"), index=False)
    print("held-out lag"); print(held_stats[["roi", "n_subjects", "mean", "sem", "q"]].round(1).to_string())
    # lag of the events after a late vs an early previous word (the other half of the region, same list; text only)
    prev_stats = fc.roi_stats(contrast(d, "prev_lat", "late", "early", "lat", times["post"]), "lat")
    prev_stats.to_csv(join(tab_dir, "prev_lat_stats.csv"), index=False)
    print("previous-word lag"); print(prev_stats[["roi", "n_subjects", "mean", "sem", "q"]].round(1).to_string())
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
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlabel("Region's mean latency (ms)"); ax.set_ylabel("Lag of late behind early events (ms)")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    fc.legible(fig, 6.5 * 0.55)   # printed width in the proposal (in), as every proposal figure
    fig.savefig(join(out, "propagation_shift.png")); plt.close(fig)
    # 4B: long - short ISI, power and latency, per electrode
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), layout="constrained")
    for ax, measure, label, ylabel in ((axes[0], "power", "Power", "Long − short ISI\n(Cohen's d units)"),
                                       (axes[1], "lat", "Latency", "Long − short ISI (ms)")):
        isi_stats = fc.roi_stats(contrast(d, "isi", "long", "short", measure, times["post"]), measure)
        isi_stats.to_csv(join(tab_dir, f"isi_{measure}_stats.csv"), index=False)
        fc.roi_dot_panel(ax, {label: isi_stats}, ylabel); ax.get_legend().remove()
        print(isi_stats[["roi", "n_subjects", "mean", "sem", "q"]].round(3).to_string())
    fc.legible(fig, 6.5 * 0.48)
    fig.savefig(join(out, "isi_power_latency.png")); plt.close(fig)
    # S5: long - short and rare - frequent words (English sessions), power and latency, as 4B
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), layout="constrained")
    for ax, measure, ylabel in ((axes[0], "power", SME_MEASURES["event_power"]), (axes[1], "lat", SME_MEASURES["latency"])):
        word_stats = {k: fc.roi_stats(contrast(d, k, a, b, measure, times["post"]), measure) for k, (a, b) in WORD_SPLITS.items()}
        for k, stats in word_stats.items():
            stats.to_csv(join(tab_dir, f"word_{k}_{measure}_stats.csv"), index=False)
            print(k, measure); print(stats[["roi", "n_subjects", "mean", "sem", "q"]].round(3).to_string())
        fc.roi_dot_panel(ax, {CONTRASTS[k]: stats for k, stats in word_stats.items()}, ylabel); ax.get_legend().remove()
    fc.legible(fig, 6.5)   # printed width in the proposal (in)
    fig.savefig(join(out, "word_contrasts.png")); plt.close(fig)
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
    ax.set_xlabel("ISI before the event (ms)"); ax.set_ylabel("Events")
    ax.legend()
    fig.tight_layout(); fig.savefig(join(out, "isi_hist.png")); plt.close(fig)

    # 4C: state before the word: partial r per electrode (sessions averaged) -> subject x lobe, t vs 0
    by_lobe = state.groupby(["sub", "lobe", "el"]).mean(numeric_only=True).groupby(["sub", "lobe"]).mean().reset_index()
    by_lobe = by_lobe.assign(roi="B-" + by_lobe["lobe"])
    state_stats = {label: fc.roi_stats(by_lobe, k) for k, label in (("isi", "Late ISI power"), ("prev", "Previous word's\nresponse"))}
    for k, stats in zip(("isi", "prev"), state_stats.values()):
        stats.to_csv(join(tab_dir, f"state_{k}_stats.csv"), index=False)
        print("state", k); print(stats[["roi", "n_subjects", "mean", "sem", "q"]].round(3).to_string())
    fig, ax = plt.subplots(figsize=(4.8, 3.2), layout="constrained")
    fc.roi_dot_panel(ax, state_stats, "r with the response")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)   # room for the stars
    ax.get_legend().remove(); fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="outside upper center")
    fc.legible(fig, 6.5 * 0.43)   # printed next to 4D
    fig.savefig(join(out, "prestimulus_state.png")); plt.close(fig)
    # 4D waveforms: the word (left) and its previous word (right) by late-ISI power at the other half; one row per region
    fig, axes = plt.subplots(len(STATE_LOBES), 2, figsize=(6.5, 3.2 * len(STATE_LOBES)), width_ratios=(1.7, 1),
                             sharey="row", layout="constrained", squeeze=False)
    for row, lb in zip(axes, STATE_LOBES):
        for ax, (split, period) in zip(row, (("state", "both"), ("state_prev", "post"))):
            for cond, color in (("high", "C3"), ("low", "C0")):
                curves = np.stack(subj_curves.loc[(split, lb, cond), "curve"].to_list())
                mu, se = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(curves))
                ax.plot(times[period], mu, color=color, label=cond); ax.fill_between(times[period], mu - se, mu + se, color=color, alpha=0.2, lw=0)
            ax.axhline(0, color="0.5", lw=0.6); ax.axvline(0, color="0.5", lw=0.8, ls="--")
            if period == "both":
                ax.axvspan(-100, 0, color="w", zorder=3); ax.axvspan(*STATE_MS, color="0.9", zorder=0)
            ax.set_xlim(-700 if period == "both" else 0, 600 if period == "both" else 1000)
            ax.set_title(f"{lb.capitalize()}, {'current' if split == 'state' else 'previous'} word", color=fc.LOBE_COLORS[lb])
        row[0].set_ylabel(YLAB)
    for ax in axes[-1]:
        ax.set_xlabel("Time from word onset (ms)")
    axes[0, -1].legend(title="Late-ISI power")
    fc.legible(fig, 6.5 * 0.55)
    fig.savefig(join(out, "prestimulus_state_waveforms.png")); plt.close(fig)

    # 3B: event-by-event connectivity between regions against the two electrodes' latency difference (bins); per subject,
    # r ~ latency difference + MNI distance, slopes t vs 0
    pairs = pairs.dropna(subset=["dlat", "r"])   # electrodes without a mean latency
    pairs = pairs.assign(bin=np.minimum(pairs["dlat"] // DLAT_BIN_MS, 6) * DLAT_BIN_MS)
    by_bin = pairs.groupby(["bin", "sub"])["r"].mean().groupby("bin").agg(["mean", "sem", "count"])
    slopes = pairs.dropna(subset=["dist"]).groupby("sub").filter(lambda g: len(g) >= 5).groupby("sub").apply(lambda g: pd.Series(
        np.linalg.lstsq(np.c_[np.ones(len(g)), g["dlat"] / 100, g["dist"] / 10], g["r"], rcond=None)[0][1:],
        index=["per_100ms", "per_10mm"]))
    tests = {k: ttest_1samp(v, 0) for k, v in slopes.items()}
    by_bin.assign(**{f"{k}_{m}": v for k, (t_, p_) in tests.items() for m, v in (("mean", slopes[k].mean()), ("t", t_), ("p", p_))},
                  n_slope=len(slopes)).to_csv(join(tab_dir, "connectivity_stats.csv"))
    print(f"[3B] {len(pairs)} pairs, {pairs['sub'].nunique()} subjects; r by latency difference:"); print(by_bin.round(4).to_string())
    print("; ".join(f"{k} {slopes[k].mean():.4f} (t = {t_:.2f}, p = {p_:.2g})" for k, (t_, p_) in tests.items()) + f"; {len(slopes)} subjects")
    fig, ax = plt.subplots(figsize=(3.6, 3.2), layout="constrained")
    ax.errorbar(by_bin.index + DLAT_BIN_MS / 2, by_bin["mean"], by_bin["sem"], fmt="o-", color="k", ms=5, lw=1.2)
    ax.set_xticks(by_bin.index + DLAT_BIN_MS / 2, [f"{b:.0f}" + ("+" if b == by_bin.index.max() else "") for b in by_bin.index])
    ax.set(xlabel="Latency difference (ms)", ylabel="Event-by-event connectivity\n(r, same − different events)")
    fc.legible(fig, 6.5 * 0.4)
    fig.savefig(join(out, "connectivity_latency.png")); plt.close(fig)

    # 1A-B: high-gamma power per subject (all electrodes; plot_boxplots' table) | responsive electrodes' mean latency (violins)
    power = pd.read_csv(fc.table_path(join(dirname(out), "burke_roi_power", "roi_power_word_on_high_gamma_per_subject.csv")))
    lat = d[d["split"] == "region"].groupby(["lobe", "el"])["el_lat"].mean().dropna()
    lat.rename("lat").to_csv(join(tab_dir, "electrode_latency.csv"))   # 1D site map (plot_study_figure)
    fig, (ax_p, ax_l) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    fc.roi_panel(ax_p, power, "cohens_d", np.random.default_rng(0), stats=fc.roi_stats(power, "cohens_d"), ylim=(None, 1.0))
    ax_p.set_ylabel("High-gamma power,\nΔ word (Cohen's d)")
    for label in ax_p.texts:   # roi_panel's region names, rotated as B's
        if label.get_text().replace("-\n", "").lower() in fc.LOBES:
            label.set(text=label.get_text().replace("-\n", ""), rotation=30, ha="right")
    parts = ax_l.violinplot([lat.loc[lb].to_numpy() for lb in fc.LOBES], showmedians=True, showextrema=False)
    for body, lb in zip(parts["bodies"], fc.LOBES):
        body.set(facecolor=fc.LOBE_COLORS[lb], edgecolor=fc.LOBE_COLORS[lb], alpha=0.6)
    parts["cmedians"].set(color="0.15", lw=1.6)
    ax_l.set_xticks(range(1, len(fc.LOBES) + 1), [lb.capitalize() for lb in fc.LOBES], rotation=30, ha="right", fontweight="bold")
    for tick, lb in zip(ax_l.get_xticklabels(), fc.LOBES):
        tick.set_color(fc.LOBE_COLORS[lb])
    ax_l.set_ylabel("Latency of responsive electrodes (ms)")
    fc.legible(fig, 6.5)
    for k, ax in enumerate((ax_p, ax_l)):   # panel letters as the proposal's \panel: bold Computer Modern, \Large at 11 pt (after legible)
        ax.text(0, 1.06, "AB"[k], transform=ax.transAxes, fontsize=14.4 * fig.get_figwidth() / 6.5, family="cmb10",
                ha="left", va="bottom")
    fig.savefig(join(out, "regions_power_latency.png")); plt.close(fig)


if __name__ == "__main__":
    main()
