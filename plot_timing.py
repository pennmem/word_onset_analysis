"""plot_timing.py -- high-gamma waveforms and condition contrasts (Figs. 2A-B, 4, 5, S2-S4).

Events and units as plot_variance_structure.py (event_mask; power in Cohen's d units: minus the session's mean ISI
power, over the pooled SD). Per responsive electrode (plot_latency.responsive), the average curve of each condition
of each split (SPLITS); mean +/- SEM across subjects per lobe (or subregion). Latency: cross-correlation
(xcorr_latency); a latency difference between two conditions = lag of one condition's average curve against the
other's. Event-by-event connectivity between two responsive electrodes of different regions (4B): r across time of
the two electrodes' curves of the same event minus that of different events (Pinheiro-Chagas et al. 2024 shuffled the
trial order; here the exact mean over all pairs of different events). State before the word (5C): per responsive
electrode and session, the partial r of the event's power with the late-ISI power before it (STATE_MS, after the previous
word's offset tail, S4), the previous word's power (same list) partialled out, and vice versa; serial-position means
removed. Waveforms (5D): events split at the session median of late-ISI power at the other half of the
electrode's region (STATE_LOBES); the high - low gap after the late-ISI window against the same distance before it
(no word yet: a state's gap fades equally in both directions, so after < before means the word erases part of it).

    python plot_timing.py [--from-pkl] [--seeds N]   (random electrode halves, default N_SPLITS; results averaged over them)
-> figures/timing/*.png, results/timing/*.csv, curves.pkl
"""
from __future__ import annotations

import os
import pickle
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
from plot_variance_structure import (CONTRASTS, ENGLISH_SHARE, LATE_ISI_MS, N_SPLITS, SME_MEASURES, electrode_templates, event_mask, screened,
                                      late_isi_power, pooled_sd, power_response, session_events, word_norms, xcorr_latency)

# split -> (conditions, period): events split per session; period "pre" = the ISI window (its end),
# "post" = after word onset, "both" = the two joined
#   isi: session median ISI; isi_q: ISI quartiles (occipital); region: subregion, all events
#   Each region's responsive electrodes are split into two random halves (--seeds splits; curves and lags are averaged over
#   them per electrode), so no electrode sorts its own events:
#   occ_lat: session median of the event's latency at occipital half 0; curves of every other electrode (occipital
#     half 1 = the benchmark)
#   held_lat: session median of the event's latency at the other half of the electrode's region (4A)
#   prev_lat: list median of that latency on the previous word of the list (does an event's delay persist? text only)
#   length, frequency: session median of the word's letters / SUBTLEX-US frequency, English sessions (S4)
#   state: session median of the event's late-ISI power (STATE_MS) at the other half of the electrode's region (5C);
#     state_prev: the previous word (same list) of those events (text)
SPLITS = {"isi": ("both",), "isi_q": ("pre",), "occ_lat": ("post",), "held_lat": ("post",),
          "prev_lat": ("post",), "region": ("post",), "length": ("post",), "frequency": ("post",),
          "state": ("both",), "state_prev": ("post",)}
WORD_SPLITS = {"length": ("long", "short"), "frequency": ("rare", "frequent")}   # S4: a - b
SEED_SPLITS = {"held_lat": ("late", "early"), "occ_lat": ("late", "early"),   # 4A, 4B: a - b
               "prev_lat": ("late", "early")}
# waveform figures: name, split, panels' regions, conditions (None: subregions with >= S2_MIN_SUBJECTS subjects),
# period, x shifted by the condition's mean ISI (one per panel), legend title, printed width (in)
WAVES = [("held_out_lag", "held_lat", ["occipital"], ("early", "late"), "post", (False,), None, 6.5 * 0.32),   # 4A
         ("wait_waveform_occipital", "isi", ["occipital"], ("long", "short"), "both", (False,), "ISI", 3.25),    # 5A
         ("offset_alignment", "isi_q", ["occipital"] * 2, ("0", "1", "2", "3"), "pre", (False, True), "ISI", 5.5),    # S3
         ("subregion_waveforms", "region", fc.LOBES, None, "post", (False,) * 6, "Subjects", 6.5)]                     # S2
YLAB = "High-gamma power\n(Cohen's d units)"
S2_MIN_SUBJECTS = 20   # subregions drawn in S2 (descriptive; tests keep fc.MIN_SUBJECTS_ROI)
STATE_MS, MIN_STATE_EVENTS = LATE_ISI_MS, 20   # 5C: late ISI (ms to the word), events per electrode-session
STATE_LOBES = ("frontal",)   # 5D waveforms: the largest partial r (5C)
GAP_TAU_MS = (200, 400)   # 5D gap test: distances from the late-ISI window (after: 100-300 ms, before: -700 to -500 ms)
MIN_PAIR_EVENTS, DLAT_BIN_MS = 20, 25   # 4C: events per electrode pair, latency-difference bins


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


def collect(save_root: str, seeds: int = 1) -> tuple[pd.DataFrame, dict, np.ndarray, dict, pd.DataFrame, pd.DataFrame]:
    """One row per electrode x split x condition: average curve, mean power, mean ISI; the electrode's mean latency.
    Also each session's median ISI (Table S1). Splits on random electrode halves: rows hold the mean over the seeds;
    SEED_SPLITS' curves are also summed per seed (`seed_sums`: (seeds, T) sum, (seeds,) sessions) for their lags."""
    lobe_of, rows, medians, seed_sums, pairs, state = fc.load_burke_maps(), [], [], {}, [], []
    templates = electrode_templates(save_root)   # one per electrode, over its sessions
    rngs = [np.random.default_rng(s) for s in range(seeds)]
    alpha_dir = power_dir(save_root, "word_on", "alpha")
    for f in tqdm(fc.session_files(power_dir(save_root, "word_on", "high_gamma"), "_power.pkl", None), desc="sessions"):
        p = fc.load_pickle(str(f)); events = session_events(p)
        if events is None or not (alpha_dir / f.name).exists():
            continue
        in_task, kept = event_mask(events, p, fc.load_pickle(str(alpha_dir / f.name)))
        usable = in_task[:, None] & kept
        p = screened(p, usable)   # both windows: the same events
        sd = pooled_sd(np.asarray(p["trial_pow_hi"], float), np.asarray(p["trial_pow_lo"], float))
        x, t = response(p); x = np.where(usable[..., None], x / sd[:, None], np.nan)
        x_pre = np.asarray(p["env_lo"], float); x_pre = np.where(usable[..., None], (x_pre - np.nanmean(x_pre, axis=(0, 2))[:, None]) / sd[:, None], np.nan)
        power = np.where(usable, power_response(p), np.nan)
        isi = np.where(in_task, np.asarray(p["blank_ms_hi"], float), np.nan)
        medians.append(np.nanmedian(isi))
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
        for a, b in combinations(np.flatnonzero(resp), 2):   # 4B: electrodes of different regions on different leads
            a, b = (a, b) if el_lat[a] <= el_lat[b] else (b, a)   # a: the earlier electrode
            both = usable[:, a] & usable[:, b]
            if lobe[a] != lobe[b] and lead[a] != lead[b] and both.sum() >= MIN_PAIR_EVENTS:
                pairs.append({"sub": str(p["sid"][0]), "lobes": f"{lobe[a]}|{lobe[b]}", "dlat": el_lat[b] - el_lat[a],
                              "dist": np.linalg.norm(xyz[a] - xyz[b]), "r": connectivity(x[both, a], x[both, b], t)})
        t_pre = p["env_lo_t0_ms"] + p["env_step_ms"] * (np.arange(x_pre.shape[-1]) + 0.5)
        late_isi = np.where(usable, late_isi_power(p), np.nan)   # events x electrodes
        for c in np.flatnonzero(resp):   # 5C: power with late ISI | previous word's power, and vice versa
            v = pd.DataFrame({"y": power[:, c], "isi": late_isi[:, c], "prev": previous_value(power[:, c], events)})
            v = v.groupby(events["serialpos"].to_numpy()).transform(lambda col: col - col.mean()).dropna()
            if len(v) >= MIN_STATE_EVENTS:
                y, pre, prev = (v[k].to_numpy() - v[k].mean() for k in ("y", "isi", "prev"))
                state.append({"sub": str(p["sid"][0]), "el": f"{p['sid'][0]}|{p['labels'][c]}", "lobe": lobe[c],
                              "isi": partial_r(y, pre, prev), "prev": partial_r(y, prev, pre)})
        for c in np.flatnonzero(resp):
            region = str(p["reg_full"][c]); region = region[2:] if region[:2] in ("L ", "R ") else region
            el, per_seed, acc = f"{p['sid'][0]}|{p['labels'][c]}", [], {}
            for s in range(seeds):   # splits on random electrode halves
                m = {"occ_lat": occ_masks[s]} if occ_masks[s] is not None and not occ[s, c] else {}   # occ_lat: not its own sorters
                held = resp & (lobe == lobe[c]) & (half[s] != half[s, c])
                if held.any():
                    held_lat = np.nanmean(latency[:, held], 1)
                    m.update(held_lat=halves(held_lat), prev_lat=previous_in_list(held_lat, events),   # 5D: by late-ISI power
                             state=halves(np.nanmean(late_isi[:, held], 1), ("low", "high")))
                    m["state_prev"] = {k: previous_value(v.astype(float), events, -1) == 1 for k, v in m["state"].items()}
                per_seed.append((s, m))
            for s, el_masks in [(None, {**masks, "region": {region: in_task}}), *per_seed]:
                for split, cond_masks in el_masks.items():
                    if split == "isi_q" and lobe[c] != "occipital":
                        continue
                    for cond, mask in cond_masks.items():
                        if (mask & usable[:, c]).sum() < 5:
                            continue
                        post = np.nanmean(x[mask, c], 0)
                        if split in SEED_SPLITS:   # per seed, for the lags (main)
                            total, n = seed_sums.setdefault((el, lobe[c], split, cond),
                                                            (np.zeros((seeds, len(post)), np.float32), np.zeros(seeds, int)))
                            total[s] += post; n[s] += 1
                        curve = {"pre": np.nanmean(x_pre[mask, c], 0), "post": post}
                        curve = {"both": np.r_[curve["pre"], post], **curve}[SPLITS[split][0]]
                        acc.setdefault((split, cond), []).append((curve, np.nanmean(isi[mask]), np.nanmean(power[mask, c]),
                                                                  np.nanmean(latency[mask, c])))
            for (split, cond), vals in acc.items():   # mean over the seeds (one value for splits without halves)
                curve, isi_m, power_m, lat_m = (np.nanmean(np.stack(v), 0) for v in zip(*vals))
                rows.append({"sub": str(p["sid"][0]), "el": el, "lobe": lobe[c], "split": split, "cond": cond, "isi": isi_m,
                             "curve": curve, "power": power_m, "el_lat": el_lat[c], "cond_lat": lat_m})
    return (pd.DataFrame(rows), {"pre": t_pre, "post": t, "both": np.r_[t_pre, t]}, np.array(medians),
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
        "--seeds": dict(type=int, default=N_SPLITS, help="random electrode halves; every result is the mean over them"),
        "--from-pkl": dict(action="store_true", help="replot from the last run's curves.pkl (no recomputation)")})
    out = args.out_dir; os.makedirs(out, exist_ok=True)
    tab_dir = dirname(fc.table_path(join(out, "x")))
    if args.from_pkl:
        with open(join(tab_dir, "curves.pkl"), "rb") as f:
            collected = pickle.load(f)
    else:   # saved on every run; read only when asked (--from-pkl), so a stale cache is never reused by default
        collected = collect(save_root, args.seeds)
        with open(join(tab_dir, "curves.pkl"), "wb") as f:
            pickle.dump(collected, f)
    d, times, medians, seed_sums, pairs, state = collected
    seeds = len(next(iter(seed_sums.values()))[1]) if seed_sums else 0
    lags = []   # SEED_SPLITS' lags per seed (from the summed curves: the per-electrode mean over sessions)
    for s in range(seeds):
        rows = pd.DataFrame([{"sub": el.split("|")[0], "lobe": lb, "el": el, "split": split, "cond": cond, "curve": total[s] / n[s]}
                             for (el, lb, split, cond), (total, n) in seed_sums.items() if n[s]])
        lags += [contrast(rows, split, *ab, "lat", times["post"]).assign(split=split) for split, ab in SEED_SPLITS.items()
                 if split in set(rows["split"])]
    lags = pd.concat(lags).groupby(["split", "sub", "lobe", "roi"], as_index=False)["lat"].mean()   # mean over the splits
    lag_stats = {split: fc.roi_stats(g, "lat") for split, g in lags.groupby("split")}
    subj_curves = d.groupby(["split", "lobe", "cond", "sub"]).agg(
        curve=("curve", lambda c: np.stack(c.to_list()).mean(0)), isi=("isi", "mean"), cond_lat=("cond_lat", "mean"))

    for name, split, lobes, conds, period, shifts, title, print_width in WAVES:
        grid = len(lobes) > 2
        fig, axes = plt.subplots(2 if grid else 1, 3 if grid else len(lobes), figsize=(11, 6.4 if split == "region" else 4.6) if grid else (5.5 * len(lobes), 3.8),
                                 sharey=True, layout="constrained", squeeze=False)
        for ax, lb, shift in zip(axes.ravel(), lobes, shifts):
            if (split, lb) not in subj_curves.index:   # no responsive electrode there (e.g. a simulation)
                ax.axis("off")
                continue
            lobe_curves = subj_curves.loc[(split, lb)]
            n_subjects = lobe_curves.index.to_frame(index=False).groupby("cond")["sub"].nunique().sort_values(ascending=False)
            shown = conds or list(n_subjects[n_subjects >= S2_MIN_SUBJECTS].index)
            colors = (plt.cm.viridis(np.linspace(0.1, 0.85, 4)) if split == "isi_q" else plt.cm.Dark2(range(8))
                    if split == "region" else ("C0", "C3") if split == "held_lat" else ("C3", "C0"))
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
            if split != "isi_q":   # S3: one region, titled once below
                ax.set_title({"isi": f"{lb.capitalize()}, by ISI length", "held_lat": f"{lb.capitalize()}, by latency\nat the other half"}.get(
                    split, lb.capitalize()), color=fc.LOBE_COLORS[lb])
            ax.set_xlabel(("Time since the previous word's offset (ms)" if shift else "Time to the next word's onset (ms)"
                           if period == "pre" else "Time from word onset (ms)") if ax in axes[-1] else "")
            if split == "region":   # subregions differ per region
                legend_fs = 7 * fig.get_figwidth() / print_width   # final printed size, so the legend is placed at it
                ax.legend(fontsize=legend_fs, loc="upper right", borderaxespad=0.2)
        for ax in axes[:, 0]:
            ax.set_ylabel(YLAB)
        if split == "region":   # headroom above the curves for the subregion legends (shared y)
            axes[0, 0].set_ylim(top=3.0)
        if split == "isi_q":
            fig.suptitle(f"Occipital ({nsub} subjects)", color=fc.LOBE_COLORS["occipital"])
        if split != "region":
            axes[0, -1].legend(title=title,
                               loc="upper right" if split == "isi_q" else "best")
        fc.legible(fig, print_width)
        fig.savefig(join(out, f"{name}.png")); plt.close(fig)

    # 4B: lag of each lobe's late vs early average curve (late - early occipital events) against the lobe's mean latency
    # held_lat: within a region (4A, text); prev_lat: after a late vs an early previous word (same list; text)
    for split, name in (("occ_lat", "propagation_shift"), ("held_lat", "held_out_lag"), ("prev_lat", "prev_lat")):
        if split in lag_stats:   # a simulation without responsive electrodes has no latency splits
            lag_stats[split].to_csv(join(tab_dir, f"{name}_stats.csv"), index=False)
            print(name); print(lag_stats[split][["roi", "n_subjects", "mean", "sem", "q"]].round(1).to_string())
    if "occ_lat" in lag_stats:
        shift_stats = lag_stats["occ_lat"]
        lag = shift_stats.assign(lobe=shift_stats["roi"].str[2:]).set_index("lobe")
        latency = (d[d["split"] == "occ_lat"].groupby(["sub", "lobe", "el"])["el_lat"].first().groupby(["sub", "lobe"]).mean()
                   .groupby("lobe").agg(["mean", "sem"]))   # electrodes' mean cross-correlation latency over events
        print(latency.round(1).to_string())
        fig, ax = plt.subplots(figsize=(5.6, 3.7), layout="constrained")
        occ_color = fc.LOBE_COLORS["occipital"]   # the split's own region (the benchmark): lines + SEM bands
        ax.axhline(lag.loc["occipital", "mean"], color=occ_color, lw=1.2, label="Occipital")
        ax.axhspan(*(lag.loc["occipital", "mean"] + np.array([-1, 1]) * lag.loc["occipital", "sem"]), color=occ_color, alpha=0.2, lw=0)
        ax.axvline(latency.loc["occipital", "mean"], color=occ_color, lw=1.2)
        ax.axvspan(*(latency.loc["occipital", "mean"] + np.array([-1, 1]) * latency.loc["occipital", "sem"]), color=occ_color, alpha=0.2, lw=0)
        for lobe in [lb for lb in fc.LOBES if lb != "occipital"]:
            ax.errorbar(latency.loc[lobe, "mean"], lag.loc[lobe, "mean"], xerr=latency.loc[lobe, "sem"], yerr=lag.loc[lobe, "sem"],
                        fmt="o", ms=6, color=fc.LOBE_COLORS[lobe], label=f"{lobe.capitalize()} {fc.stars(float(lag.loc[lobe, 'q'])) or ('n.s.' if np.isfinite(lag.loc[lobe, 'q']) else '')}")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xlabel("Region's mean latency (ms)"); ax.set_ylabel("Lag of late behind\nearly events (ms)")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        fc.legible(fig, 6.5 * 0.33)   # printed width in the paper (in); 4A-C at one printed size
        fig.savefig(join(out, "propagation_shift.png")); plt.close(fig)
    # 5B: long - short ISI, power and latency, per electrode
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), layout="constrained")
    for ax, measure, label, ylabel in ((axes[0], "power", "Power", "Long − short ISI\n(Cohen's d units)"),
                                       (axes[1], "lat", "Latency", "Long − short ISI (ms)")):
        isi_stats = fc.roi_stats(contrast(d, "isi", "long", "short", measure, times["post"]), measure)
        isi_stats.to_csv(join(tab_dir, f"isi_{measure}_stats.csv"), index=False)
        fc.roi_dot_panel(ax, {label: isi_stats}, ylabel); ax.get_legend().remove()
        print(isi_stats[["roi", "n_subjects", "mean", "sem", "q"]].round(3).to_string())
    fc.legible(fig, 6.5 * 0.48)
    fig.savefig(join(out, "isi_power_latency.png")); plt.close(fig)
    # S4: long - short and rare - frequent words (English sessions), power and latency, as 5B
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), layout="constrained")
    for ax, measure, ylabel in ((axes[0], "power", SME_MEASURES["event_power"]), (axes[1], "lat", SME_MEASURES["latency"])):
        word_stats = {k: fc.roi_stats(contrast(d, k, a, b, measure, times["post"]), measure) for k, (a, b) in WORD_SPLITS.items()}
        for k, stats in word_stats.items():
            stats.to_csv(join(tab_dir, f"word_{k}_{measure}_stats.csv"), index=False)
            print(k, measure); print(stats[["roi", "n_subjects", "mean", "sem", "q"]].round(3).to_string())
        fc.roi_dot_panel(ax, {CONTRASTS[k]: stats for k, stats in word_stats.items()}, ylabel); ax.get_legend().remove()
    fc.legible(fig, 6.5)   # printed width in the paper (in)
    fig.savefig(join(out, "word_contrasts.png")); plt.close(fig)
    print("Table S1, mean ISI of short / long:", d[d["split"] == "isi"].groupby("cond")["isi"].mean().round(0).to_dict())

    print("Table S1, ISI range (95% of session medians):", np.percentile(medians, [2.5, 97.5]).round(0))

    # 5C: state before the word: partial r per electrode (sessions averaged) -> subject x lobe, t vs 0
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
    fc.legible(fig, 6.5 * 0.43)   # printed next to 5D
    fig.savefig(join(out, "prestimulus_state.png")); plt.close(fig)
    # 5D gap test: the high - low gap GAP_TAU_MS after the late-ISI window vs. the same distance before it. A state's gap
    # fades equally in both directions, so the before side is the no-word reference: after < before, the word erases it.
    # prev_word: the previous words' gap over the word-on window (text)
    gaps = {}
    for split in ("state", "state_prev"):
        wide = d[d["split"] == split].pivot_table(index=["sub", "lobe", "el"], columns="cond", values="curve",
                                                  aggfunc=lambda c: np.stack(list(c)).mean(0)).dropna()
        gaps[split] = pd.Series(list(np.stack((wide["high"] - wide["low"]).to_list())), index=wide.index)
    tau = np.arange(100, GAP_TAU_MS[1] + 1, 10)   # ms from the window; the word comes 100 ms after it
    side = {"after": np.stack([np.interp(STATE_MS[1] + tau, times["both"], v) for v in gaps["state"]]),
            "before": np.stack([np.interp(STATE_MS[0] - tau, times["both"], v) for v in gaps["state"]])}
    in_tau, word_on = tau >= GAP_TAU_MS[0], (times["post"] >= 0) & (times["post"] < 600)
    g = gaps["state"].index.to_frame(index=False).assign(**{k: v[:, in_tau].mean(1) for k, v in side.items()})
    g = pd.concat([g.assign(change=g["after"] - g["before"]), gaps["state_prev"].index.to_frame(index=False).assign(
        prev_word=[v[word_on].mean() for v in gaps["state_prev"]])]).groupby(["sub", "lobe"]).mean(numeric_only=True).reset_index()
    gap_stats = pd.concat([fc.roi_stats(g.assign(roi="B-" + g["lobe"]), k).assign(measure=k)
                           for k in ("before", "after", "change", "prev_word")])
    gap_stats.to_csv(join(tab_dir, "state_gap_stats.csv"), index=False)
    print("state gap"); print(gap_stats[["measure", "roi", "n_subjects", "mean", "sem", "q"]].round(3).to_string())
    # 5D: the word by late-ISI power at the other half (left) | the high - low gap after word onset, and (dashed) the gap the
    # same distance before the late-ISI window, mirrored about its centre: the fade without a word (right); one row per region
    fig, axes = plt.subplots(len(STATE_LOBES), 2, figsize=(6.5, 3.2 * len(STATE_LOBES)), width_ratios=(1.3, 1),
                             layout="constrained", squeeze=False)
    for (ax, ax_gap), lb in zip(axes, STATE_LOBES):
        if not all(("state", lb, c) in subj_curves.index for c in ("high", "low")):   # e.g. a null simulation
            continue
        for cond, color in (("high", "C3"), ("low", "C0")):
            curves = np.stack(subj_curves.loc[("state", lb, cond), "curve"].to_list())
            mu, se = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(curves))
            ax.plot(times["both"], mu, color=color, label=cond); ax.fill_between(times["both"], mu - se, mu + se, color=color, alpha=0.2, lw=0)
        ax.axhline(0, color="0.5", lw=0.6); ax.axvline(0, color="0.5", lw=0.8, ls="--")
        ax.axvspan(-100, 0, color="w", zorder=3); ax.axvspan(*STATE_MS, color="0.9", zorder=0)
        ax.set(xlim=(-700, 600), xlabel="Time from word onset (ms)", ylabel=YLAB)
        ax.set_title(f"{lb.capitalize()}, by late-ISI power", color=fc.LOBE_COLORS[lb])
        ax.legend(title="Late-ISI power", loc="upper left")
        in_lb = gaps["state"].index.get_level_values("lobe") == lb
        subs = gaps["state"].index.get_level_values("sub")[in_lb]
        after_t = STATE_MS[1] + tau   # 0-300 ms from word onset; before: sum(STATE_MS) - after_t = -400 to -700 ms
        for k, ls, label in (("after", "-", "Word"), ("before", "--", "Baseline\n(mirrored)")):
            curves = pd.DataFrame(side[k][in_lb]).groupby(subs).mean().to_numpy()
            mu, se = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(curves))
            ax_gap.plot(after_t, mu, color="k", ls=ls, label=label); ax_gap.fill_between(after_t, mu - se, mu + se, color="k", alpha=0.15, lw=0)
        test = STATE_MS[1] + np.array(GAP_TAU_MS)   # the stretch averaged in state_gap_stats
        ax_gap.plot(test, [0.02, 0.02], color="k", lw=2.5, solid_capstyle="butt", transform=ax_gap.get_xaxis_transform())
        ax_gap.set(xlim=(after_t[0], after_t[-1]), ylim=(0, None), xlabel="Time from word onset (ms)", ylabel="High − low")
        ax_gap.legend(loc="lower left", bbox_to_anchor=(0, 0.06))
        ax_gap.set_title(f"{lb.capitalize()}, high − low", color=fc.LOBE_COLORS[lb])
    fc.legible(fig, 6.5 * 0.55)
    fig.savefig(join(out, "prestimulus_state_waveforms.png")); plt.close(fig)

    # 4C: event-by-event connectivity between regions against the two electrodes' latency difference (bins); per subject,
    # r ~ latency difference + MNI distance, slopes t vs 0; dashed: r with distance held at the subject's mean (its slope)
    if len(pairs):   # a null simulation has (almost) no responsive pairs
        pairs = pairs.dropna(subset=["dlat", "r"])   # electrodes without a mean latency
        pairs = pairs.assign(bin=np.minimum(pairs["dlat"] // DLAT_BIN_MS, 6) * DLAT_BIN_MS)
        by_bin = pairs.groupby(["bin", "sub"])["r"].mean().groupby("bin").agg(["mean", "sem", "count"])
        slopes = pairs.dropna(subset=["dist"]).groupby("sub").filter(lambda g: len(g) >= 5).groupby("sub").apply(lambda g: pd.Series(
            np.linalg.lstsq(np.c_[np.ones(len(g)), g["dlat"] / 100, g["dist"] / 10], g["r"], rcond=None)[0][1:],
            index=["per_100ms", "per_10mm"]))
        tests = {k: ttest_1samp(v, 0) for k, v in slopes.items()}
        by_bin.assign(**{f"{k}_{m}": v for k, (t_, p_) in tests.items() for m, v in (("mean", slopes[k].mean()), ("t", t_), ("p", p_))},
                      n_slope=len(slopes)).to_csv(join(tab_dir, "connectivity_stats.csv"))
        print(f"[4C] {len(pairs)} pairs, {pairs['sub'].nunique()} subjects; r by latency difference:"); print(by_bin.round(4).to_string())
        print("; ".join(f"{k} {slopes[k].mean():.4f} (t = {t_:.2f}, p = {p_:.2g})" for k, (t_, p_) in tests.items()) + f"; {len(slopes)} subjects")
        fixed = pairs.join(slopes["per_10mm"], on="sub", how="inner")
        fixed = fixed.assign(r=fixed["r"] - fixed["per_10mm"] * (fixed["dist"] - fixed.groupby("sub")["dist"].transform("mean")) / 10)
        by_bin_fixed = fixed.groupby(["bin", "sub"])["r"].mean().groupby("bin").agg(["mean", "sem"])
        fig, ax = plt.subplots(figsize=(4.6, 2.8), layout="constrained")
        ax.errorbar(by_bin.index + DLAT_BIN_MS / 2, by_bin["mean"], by_bin["sem"], fmt="o-", color="k", ms=5, lw=1.2, label="Measured")
        ax.errorbar(by_bin_fixed.index + DLAT_BIN_MS / 2 + 3, by_bin_fixed["mean"], by_bin_fixed["sem"], fmt="o--", color="0.55", ms=4,
                    lw=1.2, label="Distance held fixed")
        ax.legend(loc="upper right")
        ax.set_xticks(by_bin.index + DLAT_BIN_MS / 2, [f"{b:.0f}" + ("+" if b == by_bin.index.max() else "") if b % 50 == 0 else ""
                                                        for b in by_bin.index])
        ax.set(xlabel="Latency difference (ms)", ylabel="Event-by-event connectivity\n(r, same − different events)")
        fc.legible(fig, 6.5 * 0.31)
        fig.savefig(join(out, "connectivity_latency.png")); plt.close(fig)

    # 2A-B (violins, median line): high-gamma power per subject (all electrodes; plot_boxplots' tables, stars: BH-FDR q)
    # | responsive electrodes' mean latency
    stem = fc.table_path(join(dirname(out), "burke_roi_power", "roi_power_word_on_high_gamma"))
    power, q = pd.read_csv(f"{stem}_per_subject.csv"), pd.read_csv(f"{stem}_stats.csv").set_index("roi")["q"]
    lat = d[d["split"] == "region"].groupby(["lobe", "el"])["el_lat"].mean().dropna()
    lat.rename("lat").to_csv(join(tab_dir, "electrode_latency.csv"))   # 2D site map (plot_study_figure)
    lat.groupby("lobe").describe(percentiles=[0.1, 0.5, 0.9]).to_csv(join(tab_dir, "electrode_latency_stats.csv"))   # 2B text
    fig, (ax_p, ax_l) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for ax, values, ylabel in ((ax_p, power.set_index(power["roi"].str[2:])["cohens_d"], "High-gamma power,\nΔ word (Cohen's d)"),
                               (ax_l, lat, "Latency of responsive electrodes (ms)")):
        parts = ax.violinplot([values.loc[lb].to_numpy() for lb in fc.LOBES], showmedians=True, showextrema=False)
        for body, lb in zip(parts["bodies"], fc.LOBES):
            body.set(facecolor=fc.LOBE_COLORS[lb], edgecolor=fc.LOBE_COLORS[lb], alpha=0.6)
        parts["cmedians"].set(color="0.15", lw=1.6)
        ax.set_xticks(range(1, len(fc.LOBES) + 1), [lb.capitalize() for lb in fc.LOBES], rotation=30, ha="right", fontweight="bold")
        for tick, lb in zip(ax.get_xticklabels(), fc.LOBES):
            tick.set_color(fc.LOBE_COLORS[lb])
        ax.set_ylabel(ylabel)
    ax_p.axhline(0, color="0.5", lw=0.6)
    for i, lb in enumerate(fc.LOBES, 1):
        ax_p.text(i, power.loc[power["roi"] == f"B-{lb}", "cohens_d"].max(), fc.stars(q.get(f"B-{lb}", np.nan)), ha="center", va="bottom")
    fc.legible(fig, 6.5)
    for k, ax in enumerate((ax_p, ax_l)):   # panel letters as the paper's \panel: bold Computer Modern, \Large at 11 pt (after legible)
        ax.text(0, 1.06, "AB"[k], transform=ax.transAxes, fontsize=14.4 * fig.get_figwidth() / 6.5, family="cmb10",
                ha="left", va="bottom")
    fig.savefig(join(out, "regions_power_latency.png")); plt.close(fig)


if __name__ == "__main__":
    main()
