"""plot_variance_structure.py -- where the event response varies.

Reads compute.py's power pickles (alpha, high gamma). Every figure's rules (event_mask, imported by the other plot
scripts): scored lists, serial position 2 on (position 1 follows the countdown, with no ISI before it), outlier
events dropped per electrode (whole-clip high-gamma peak, log event high-gamma or alpha power > OUTLIER_MAD x MAD).
Random electrode halves: N_SPLITS of them, results averaged over the splits.
Power: the event's power minus the session's mean ISI power, over the pooled SD of Cohen's d (its mean over events
is Cohen's d; both constants from all the session's events). Latency: cross-correlation (xcorr_latency).

  1. Variance components (Fig. 3; mixed_models.R variance): DeHaan 2026 ch. 3's random intercepts (word, serial
     position, list, subject, subject:word, session, subject:serial position, list:serial position, list in
     session, session:serial position), plus region, electrode, electrode in session and the event shared by a
     lobe's electrodes; residual: electrode and event. Every electrode (--max-electrodes M: at most M random
     electrodes per subject and lobe, seed 0; every run refits, --from-csv replots). Stacked shares per lobe, high-gamma power (A) and
     latency (B), one legend; shaded: 95% CI of each border (delta method).
  2. Alpha vs high gamma (Fig. S1B): per subject r across electrodes of Cohen's d and of |Cohen's d|; per lobe,
     subjects' mean r vs 0, BH-FDR over lobes.
  3. Carry-over (responsive electrodes): per electrode-session, serial-position means out, r between each event's
     high-gamma response and the one 1 / 2 events back in the same list. Sessions -> electrode -> subject x lobe;
     t vs 0, BH-FDR over lobes (fc.roi_stats).
  4. --recall (Fig. 6; responsive electrodes): recall predicted per region (mixed_models.R predict; logistic, DeHaan's 10 task
     terms) from the event's high-gamma power, its latency, the late-ISI power before it (LATE_ISI_MS, after the
     previous word's offset tail; as Fig. 5C) and the previous event's power, then the same plus word length and
     frequency (English sessions); every predictor z-scored within session and region (log-odds per SD). Corrected for
     measurement noise: estimates (and SEs) over the square root of their predictor's split-half reliability
     (recall_reliability; Spearman's correction: log-odds per SD of the region's state).
  5. --recall (Fig. 5C): on the same region means, the partial r of the event's power (latency) with the late-ISI power
     before it, the previous event's power (latency) partialled out, and vice versa; corrected for measurement noise.
-> figures/variance_structure/*.png (tables and model fits: results/variance_structure/)

    python plot_variance_structure.py [--from-csv] [--cores C] [--max-electrodes M]
    python plot_variance_structure.py --recall --out-dir figures/recall
"""
from __future__ import annotations

import functools
import glob
import os
import subprocess
from os.path import join

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from statsmodels.stats.multitest import multipletests
from tqdm.auto import tqdm

import fc_comparison_functions as fc
import project_paths
from compute import power_dir
from plot_latency import PEAK_WIN_MS, half_max, response, responsive

BEH = "word_on"
OUTLIER_MAD = 10
N_SPLITS = 200   # random electrode halves (Figs. 4A-B, 5D, 6B): every result is the mean over the splits
LMM_MAX_ELECTRODES = None   # every electrode (a number: at most that many random electrodes per subject and lobe)
SP_RANGE = (2, np.inf)   # every position but the first (FR1 / catFR1 lists of 12 words, pyFR 15)
BANDS = {"high_gamma": "High-gamma power", "latency": "High-gamma latency\n(responsive electrodes)"}
GROUPS = {   # stacked share segments: label -> (model terms, colour)
    "Subject": (["subject"], "#1f4fa3"), "Region": (["region"], "#17becf"), "Electrode": (["electrode"], "#d62728"),
    "Electrode:Session": (["elsess"], "#f2c12e"),
    "Session": (["session"], "#8c564b"), "Session:List": (["sess_list"], "#ff7f0e"),
    "Task (serial position, list, item)": (["sp", "list", "item", "subj_item", "subj_sp", "list_sp", "sess_sp"], "#2ca02c"),
    "Event": (["event"], "#7b4fa3"),
    "Residual (electrode, event)": (["Residual"], "#d9d9d9")}

def robust_ok(v: np.ndarray) -> np.ndarray:
    """(trials, electrodes) True where the event is not a robust outlier of its electrode."""
    med = np.nanmedian(v, 0); mad = np.nanmedian(np.abs(v - med), 0) * 1.4826
    return np.abs(v - med) <= OUTLIER_MAD * mad


def event_mask(events: pd.DataFrame, hg_pkl: dict, alpha_pkl: dict) -> tuple[np.ndarray, np.ndarray]:
    """Every figure's events: (in_task (events,), kept (events, electrodes)) -- scored list and serial position in
    SP_RANGE; power (both bands) not an outlier of its electrode (robust_ok) in either window. The two windows are
    screened alike (equal lengths, same measure): screening word on only lowered Δ word."""
    in_task = (events["trial"].to_numpy(float) >= 1) & events["serialpos"].between(*SP_RANGE).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        kept = np.all([robust_ok(np.log(np.asarray(pkl[w], float))) for pkl in (hg_pkl, alpha_pkl)
                       for w in ("trial_pow_hi", "trial_pow_lo")], 0)
    return in_task, kept


def screened(pkl: dict, usable: np.ndarray) -> dict:
    """The pickle with unusable (event, electrode)s NaN in both windows: every word-off mean (Δ word, curves, late ISI,
    pooled SD) is then over the same events as word on."""
    return {**pkl, **{k: np.where(usable if k.startswith("trial") else usable[..., None], np.asarray(pkl[k], float), np.nan)
                      for k in ("trial_pow_hi", "trial_pow_lo", "env_hi", "env_lo") if k in pkl}}


def session_events(hg_pkl: dict) -> pd.DataFrame | None:
    """The session's word events in the pickle's order; None if they do not match it."""
    events = fc.load_events(fc.dfrow_from_sid(hg_pkl["sid"]), BEH)
    events = events[np.asarray(events.attrs["mask"], bool)].reset_index(drop=True)
    return events if len(events) == len(np.asarray(hg_pkl["trial_pow_hi"])) else None


def usable_sessions(save_root: str):
    """Per session with both bands: ({band: power pickle}, usable (events, electrodes): in_task & kept)."""
    dirs = {band: power_dir(save_root, BEH, band) for band in ("alpha", "high_gamma")}
    for f in tqdm(fc.session_files(dirs["high_gamma"], "_power.pkl", None), desc="sessions"):
        if not (dirs["alpha"] / f.name).exists():
            continue
        pkls = {band: fc.load_pickle(str(d / f.name)) for band, d in dirs.items()}
        events = session_events(pkls["high_gamma"])
        if events is not None:
            in_task, kept = event_mask(events, pkls["high_gamma"], pkls["alpha"])
            usable = in_task[:, None] & kept
            yield {band: screened(p, usable) for band, p in pkls.items()}, usable


def electrode_templates(save_root: str) -> dict:
    """Electrode -> its average high-gamma curve over all its sessions (usable events, Cohen's d units, sessions
    weighted equally): the one template of its single-event cross-correlation latencies, so every session shares
    the template's half-maximum (a per-session template moves it with each session's noise)."""
    curves = {}
    for pkls, usable in usable_sessions(save_root):
        p = pkls["high_gamma"]; x = response(p)[0] / pooled_sd(np.asarray(p["trial_pow_hi"], float), np.asarray(p["trial_pow_lo"], float))[:, None]
        for c in np.flatnonzero(usable.sum(0) >= 20):
            curves.setdefault(f"{p['sid'][0]}|{p['labels'][c]}", []).append(np.nanmean(x[usable[:, c], c], 0))
    return {el: np.mean(v, 0) for el, v in curves.items()}


LATE_ISI_MS = (-300, -100)   # late ISI (ms to the word): after the previous word's offset tail (Fig. S3)


def late_isi_power(pkl: dict) -> np.ndarray:
    """(events, electrodes) high-gamma power in LATE_ISI_MS minus the electrode's mean ISI power, over the pooled SD
    (Cohen's d units, as power_response)."""
    env = np.asarray(pkl["env_lo"], float)
    t = pkl["env_lo_t0_ms"] + pkl["env_step_ms"] * (np.arange(env.shape[-1]) + 0.5)
    late = np.nanmean(env[..., (t >= LATE_ISI_MS[0]) & (t < LATE_ISI_MS[1])], -1)
    return (late - np.nanmean(env, axis=(0, 2))) / pooled_sd(np.asarray(pkl["trial_pow_hi"], float), np.asarray(pkl["trial_pow_lo"], float))


def power_response(pkl: dict) -> np.ndarray:
    """(events, electrodes) event power minus the session's mean ISI power, over the pooled SD of Cohen's d."""
    on, off = np.asarray(pkl["trial_pow_hi"], float), np.asarray(pkl["trial_pow_lo"], float)
    return (on - np.nanmean(off, 0)) / pooled_sd(on, off)


def pooled_sd(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """(electrodes,) the pooled SD of helper.cohens_d, over each electrode's finite (screened) events."""
    n_hi, n_lo = np.isfinite(hi).sum(0), np.isfinite(lo).sum(0)
    return np.sqrt(((n_hi - 1) * np.nanvar(hi, 0, ddof=1) + (n_lo - 1) * np.nanvar(lo, 0, ddof=1)) / (n_hi + n_lo - 2))


def lag_r(v: np.ndarray, sp: np.ndarray, lst: np.ndarray, lag: int) -> float:
    """r between each event's value and the value `lag` words earlier in the same list; NaN below 10 pairs."""
    now, earlier = v[lag:], v[:-lag]
    paired = (lst[lag:] == lst[:-lag]) & (sp[lag:] == sp[:-lag] + lag) & np.isfinite(now) & np.isfinite(earlier)
    return np.corrcoef(now[paired], earlier[paired])[0, 1] if paired.sum() >= 10 else np.nan


def xcorr_latency(x: np.ndarray, t: np.ndarray, max_lag_ms: float = 200,
                  tmp: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(latency, best r) per event by cross-correlation (Woody 1967): the electrode's average curve (template, zero
    before word onset) slid over each event's curve within PEAK_WIN_MS (the word-on window); latency = template half-max latency + the lag
    of the best Pearson r (all events kept); NaN where the template has no half-max.
    `tmp`: another template (electrode_templates: the electrode's average over its sessions; or the other
    condition's average when x holds condition averages)."""
    tmp = np.nanmean(x, 0) if tmp is None else tmp
    template_latency = half_max(tmp, t)[0]
    if not np.isfinite(template_latency):
        return np.full(len(x), np.nan), np.full(len(x), np.nan)
    step = t[1] - t[0]; max_lag = int(round(max_lag_ms / step))
    window = np.flatnonzero((t >= PEAK_WIN_MS[0]) & (t < PEAK_WIN_MS[1]))
    padded = np.r_[np.zeros(max_lag), tmp, np.zeros(max_lag)]
    shifted = np.stack([padded[max_lag + window - lag] for lag in range(-max_lag, max_lag + 1)], 1)
    shifted = (shifted - shifted.mean(0)) / (shifted.std(0) + 1e-12)
    events = x[:, window]; events = (events - events.mean(1, keepdims=True)) / (events.std(1, keepdims=True) + 1e-12)
    r = events @ shifted / len(window)
    best = np.nanargmax(np.where(np.isfinite(r), r, -np.inf), 1)
    return template_latency + (best - max_lag) * step, r[np.arange(len(x)), best]


def task_columns(w: pd.DataFrame) -> pd.DataFrame:
    """Per event: serial position, list, word."""
    item = w["item_name"] if "item_name" in w else w["item"]
    return pd.DataFrame({"sp": w["serialpos"].to_numpy(int), "list": w["trial"].to_numpy(int),
                         "item": item.astype(str).str.upper().to_numpy()})


SME_MEASURES = {"event_power": "Event high-gamma power\n(Cohen's d units)", "latency": "Latency (ms)"}   # Fig. S5 y labels
# Fig. S5 word contrasts (plot_timing): session median split, x tick label (frequency as rare - frequent)
CONTRASTS = {"length": "Long −\nshort", "frequency": "Rare −\nfrequent"}
ENGLISH_SHARE = 0.9   # sessions with >= 90% of words in SUBTLEX-US (the rest use the Spanish word pool)


@functools.lru_cache
def subtlex_frequency() -> dict:
    """Word (lower case) -> SUBTLEX-US log10 frequency (paths.word_norms)."""
    subtlex = pd.read_csv(project_paths.get("word_norms") / "subtlex" / "x" / "SUBTLEXus74286wordstextversion.txt", sep="\t")
    return dict(zip(subtlex["Word"].astype(str).str.lower(), subtlex["Lg10WF"]))


def word_norms(items: pd.Series) -> pd.DataFrame:
    """Per word: letters and SUBTLEX-US log10 frequency (paths.word_norms); a plural falls back to its singular
    (catFR pools)."""
    tables = {"frequency": subtlex_frequency()}

    def lookup(word: str, table: dict) -> float:
        for form in (word, word[:-3] + "y" if word.endswith("ies") else "", word[:-2] if word.endswith("es") else "",
                     word[:-1] if word.endswith("s") else ""):
            if form in table:
                return table[form]
        return np.nan
    words = pd.Series(items.unique()); lower = words.str.lower()
    return pd.DataFrame({"length": words.str.len().to_numpy(float),
                         **{k: lower.map(lambda w, t=t: lookup(w, t)).to_numpy(float) for k, t in tables.items()}},
                        index=words)


# Fig. 6 recall model: predictor -> x tick label; the brain model, then the same + the word's own features
PREDICTORS = {"event_power": "Event\npower", "latency": "Latency", "late_isi": "Late-ISI\npower",
              "prev_power": "Previous\nevent", "word_length": "Word\nlength", "word_frequency": "Word\nfrequency"}
RECALL_MODELS = {"brain": list(PREDICTORS)[:4], "word": list(PREDICTORS)}


def recall_model_table(tdir: str) -> None:
    """4. Per word event x region: high-gamma power during the event and its latency averaged over the region's
    responsive electrodes (those given a latency), the late-ISI power before it and the previous event's power (same
    list), and word length
    and frequency (English sessions); each z-scored within session and region -> recall_model.csv (mixed_models.R
    predict)."""
    words = pd.read_csv(join(tdir, "behaviour.csv"))
    words = words.join(word_norms(words["item"]), on="item").rename(columns={"length": "word_length", "frequency": "word_frequency"})
    words_by_session = {sess: w.set_index("event") for sess, w in words.groupby("session")}
    rows = []
    for path in tqdm(sorted(glob.glob(join(tdir, "sme", "*.npz"))), desc="recall model"):
        arrays = np.load(path); sess = str(arrays["session"])
        if sess not in words_by_session:
            continue
        session_words = words_by_session[sess].reindex(arrays["event"]).reset_index()
        if session_words["word_frequency"].notna().mean() < ENGLISH_SHARE:
            session_words[["word_length", "word_frequency"]] = np.nan
        for lobe in np.unique(arrays["lobe"]):
            in_lobe = (arrays["lobe"] == lobe) & np.isfinite(arrays["latency"]).any(0)   # responsive electrodes
            if not in_lobe.any():
                continue
            with np.errstate(all="ignore"):
                region = session_words.assign(lobe=lobe, event_power=np.nanmean(arrays["event_power"][:, in_lobe], 1),
                                              latency=np.nanmean(arrays["latency"][:, in_lobe], 1),
                                              late_isi=np.nanmean(arrays["late_isi"][:, in_lobe], 1))
            previous = region.set_index(["list", "sp"])["event_power"]
            region["prev_power"] = previous.reindex(pd.MultiIndex.from_arrays([region["list"], region["sp"] - 1])).to_numpy()
            rows.append(region)
    table = pd.concat(rows, ignore_index=True).dropna(subset=["recalled", *RECALL_MODELS["brain"]])
    for c in PREDICTORS:
        table[c] = table.groupby(["session", "lobe"])[c].transform(lambda v: (v - v.mean()) / v.std())
    table.to_csv(join(tdir, "recall_model.csv"), index=False)
    print(table.groupby("lobe").agg(rows=("recalled", "size"), subjects=("subject", "nunique")).to_string())


def recall_reliability(save_root: str, lobe_of: dict) -> pd.DataFrame:
    """4. Reliability of the recall predictors (region means over responsive electrodes): per session x lobe
    (>= 2 electrodes), electrodes split into N_SPLITS random halves, serial-position and list means out; r between the
    halves' event power, latency (mean of the electrodes' latencies, the predictor) and late-ISI power, mean over the
    splits. Per lobe: mean r over subjects, Spearman-Brown to the whole region (rel)."""
    templates, rng, rows = electrode_templates(save_root), np.random.default_rng(0), []
    for pkls, usable in usable_sessions(save_root):
        p = pkls["high_gamma"]; sub = str(p["sid"][0])
        task = session_events(p)[["serialpos", "trial"]].to_numpy()
        lobe = np.array([r.split("-", 1)[1] if r else None for r in fc.roi_of_reg_full(p["reg_full"], lobe_of)], dtype=object)
        curves, t = response(p); curves[~usable] = np.nan
        power, late = (np.where(usable, f(p), np.nan) for f in (power_response, late_isi_power))
        latency, tmp = np.full(power.shape, np.nan), {}
        for c in np.flatnonzero(responsive(p) & (lobe != None) & (usable.sum(0) >= 20)):  # noqa: E711
            tmp[c] = templates.get(f"{sub}|{p['labels'][c]}")
            latency[usable[:, c], c] = xcorr_latency(curves[usable[:, c], c], t, tmp=tmp[c])[0]
        for lb in sorted(set(lobe[list(tmp)])):   # sorted: the same random halves on every run
            els = [c for c in tmp if lobe[c] == lb and np.isfinite(latency[:, c]).any()]
            if len(els) < 2:
                continue
            in_half = np.zeros((N_SPLITS, len(els)), bool)   # splits x electrodes: half 0
            for k in range(N_SPLITS):
                in_half[k, rng.permutation(len(els))[:(len(els) + 1) // 2]] = True
            for m, v in (("event_power", power), ("latency", latency), ("late_isi", late)):
                ok_v, halves = np.isfinite(v[:, els]), []
                for h in (in_half, ~in_half):   # (events, splits) half means, serial-position then list means out
                    with np.errstate(all="ignore"):
                        hm = pd.DataFrame(np.where(ok_v, v[:, els], 0) @ h.T / (ok_v @ h.T.astype(float)))
                    hm = hm - hm.groupby(task[:, 0]).transform("mean")
                    halves.append((hm - hm.groupby(task[:, 1]).transform("mean")).to_numpy())
                ok = np.isfinite(halves[0]) & np.isfinite(halves[1])
                r = [np.corrcoef(halves[0][ok[:, k], k], halves[1][ok[:, k], k])[0, 1] for k in range(N_SPLITS) if ok[:, k].sum() >= 50]
                if r:
                    rows.append({"subject": sub, "lobe": lb, "measure": m, "r": np.mean(r)})
    per_subject = pd.DataFrame(rows).groupby(["lobe", "measure", "subject"])["r"].mean()
    out = per_subject.groupby(["lobe", "measure"]).agg(r_half="mean", sem_half="sem", n_subjects="size").reset_index()
    return out.assign(rel=lambda d: 2 * d["r_half"] / (1 + d["r_half"]),   # SEM through Spearman-Brown (delta method)
                      rel_sem=lambda d: d["sem_half"] * 2 / (1 + d["r_half"]) ** 2)


def recall_model_figure(tdir: str, out_dir: str) -> None:
    """4. Fig. 6 (recall_model.png): A, log-odds of recall per SD of each predictor of the brain model (word identity and
    task controlling for the item and task terms), per region, corrected for measurement noise (estimate +/- SE over
    the square root of the reliability; Wald z on the observed estimate, BH-FDR over regions); B, the reliability of power, latency
    and late-ISI power
    (mean +/- SEM over subjects). The word model (+ word length and frequency) is a supplement check, in
    recall_model_stats.csv."""
    fixed = pd.read_csv(join(tdir, "recall_model_fixed.csv")).query("term != '(Intercept)'")
    fixed["p"] = 2 * tdist.sf(np.abs(fixed["est"] / fixed["se"]), np.inf)
    fixed["q"] = fixed.groupby(["model", "term"])["p"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
    fixed = fixed.assign(roi="B-" + fixed["lobe"], mean=fixed["est"], sem=fixed["se"])
    rel = pd.read_csv(join(tdir, "recall_reliability.csv")).set_index(["lobe", "measure"])["rel"]   # measurement noise
    fixed["rel"] = [rel.get((lb, {"prev_power": "event_power"}.get(k, k)), 1.0) for lb, k in zip(fixed["lobe"], fixed["term"])]
    fixed = fixed.assign(est_corrected=fixed["est"] / np.sqrt(fixed["rel"]), se_corrected=fixed["se"] / np.sqrt(fixed["rel"]))   # per SD of the region's state
    base = pd.read_csv(join(tdir, "behaviour.csv"))["recalled"].mean()   # recall rate over events (text: one SD from base to ...)
    to_p = lambda b: 1 / (1 + np.exp(-(np.log(base / (1 - base)) + b)))
    fixed = fixed.assign(base_rate=base, recall_measured=to_p(fixed["est"]), recall_corrected=to_p(fixed["est_corrected"]))
    fixed.to_csv(join(tdir, "recall_model_stats.csv"), index=False)
    print(fixed[["model", "term", "lobe", "nsub", "est", "se", "q"]].round(4).to_string(index=False))
    reliability = pd.read_csv(join(tdir, "recall_reliability.csv")).assign(roi=lambda d: "B-" + d["lobe"], mean=lambda d: d["rel"],
                                                                          sem=lambda d: d["rel_sem"], q=np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), width_ratios=(2, 1.3), layout="constrained")
    brain = fixed[fixed["model"] == "brain"].assign(mean=lambda d: d["est_corrected"], sem=lambda d: d["se_corrected"])
    fc.roi_dot_panel(axes[0], {PREDICTORS[k]: brain[brain["term"] == k] for k in RECALL_MODELS["brain"]}, "Log-odds of recall per SD")
    fc.roi_dot_panel(axes[1], {PREDICTORS[k]: reliability[reliability["measure"] == k] for k in ("event_power", "latency", "late_isi")}, "Split-half reliability")
    axes[1].set_ylim(0, 1)
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes:
        ax.get_legend().remove()
    fig.legend(handles, labels, ncol=6, loc="outside upper center", handletextpad=0.1, columnspacing=0.8)
    fc.legible(fig, 6.5)
    for k, ax in enumerate(axes):   # panel letters as the paper's \panel (after legible)
        ax.text(-0.12, 1.02, "AB"[k], transform=ax.transAxes, fontsize=14.4 * fig.get_figwidth() / 6.5, family="cmb10",
                ha="right", va="bottom")
    fig.savefig(join(out_dir, "recall_model.png")); plt.close(fig)


MIN_STATE_EVENTS = 20   # 5C: events per session and region


def partial_r(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """r of a and b with c regressed out of both (all centred)."""
    residual = lambda v: v - c * (v @ c) / (c @ c)
    return np.corrcoef(residual(a), residual(b))[0, 1]


def state_figure(tdir: str, out_dir: str) -> None:
    """5. Fig. 5C (prestimulus_state.png): per session x region (recall_model.csv), the partial r of the event's power
    (latency) with the late-ISI power before it, the previous event's power (latency; same list) partialled out, and
    vice versa; serial-position means out. Sessions -> subject x region, t vs 0, BH-FDR over regions (fc.roi_stats);
    mean and SEM over the square root of both variables' reliability (recall_reliability; measured: *_measured)."""
    table = pd.read_csv(join(tdir, "recall_model.csv"))
    rel = pd.read_csv(join(tdir, "recall_reliability.csv")).set_index(["lobe", "measure"])["rel"]
    rows = []
    for (sub, _, lobe), g in table.groupby(["subject", "session", "lobe"]):
        g = g.set_index(["list", "sp"]); sp = g.index.get_level_values("sp")
        before = pd.MultiIndex.from_arrays([g.index.get_level_values("list"), sp - 1])
        for m in ("event_power", "latency"):
            v = pd.DataFrame({"y": g[m].to_numpy(), "isi": g["late_isi"].to_numpy(), "prev": g[m].reindex(before).to_numpy()})
            v = v.groupby(sp).transform(lambda col: col - col.mean()).dropna()
            if len(v) >= MIN_STATE_EVENTS:
                y, isi, prev = (v[k].to_numpy() - v[k].mean() for k in ("y", "isi", "prev"))
                rows.append({"sub": sub, "lobe": lobe, "measure": m, "isi": partial_r(y, isi, prev), "prev": partial_r(y, prev, isi)})
    by_lobe = pd.DataFrame(rows).groupby(["sub", "lobe", "measure"]).mean().reset_index().assign(roi=lambda d: "B-" + d["lobe"])
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 4.0), sharey=True, layout="constrained")
    for ax, m in zip(axes, ("event_power", "latency")):
        stats = {}
        for k, label, other in (("isi", "Late ISI", "late_isi"), ("prev", "Previous\nevent", m)):
            s = fc.roi_stats(by_lobe[by_lobe["measure"] == m], k)
            s["rel_y"], s["rel_x"] = ([rel.get((roi[2:], v), np.nan) for roi in s["roi"]] for v in (m, other))
            scale = np.sqrt(s["rel_y"] * s["rel_x"])
            s = s.assign(mean_measured=s["mean"], sem_measured=s["sem"], mean=s["mean"] / scale, sem=s["sem"] / scale)
            s.to_csv(join(tdir, f"state_{k}_{m}_stats.csv"), index=False)
            print("state", k, m); print(s[["roi", "n_subjects", "mean_measured", "mean", "sem", "q"]].round(3).to_string())
            stats[label] = s
        fc.roi_dot_panel(ax, stats, "Partial r with the response" if m == "event_power" else "")
        ax.set_title({"event_power": "Power", "latency": "Latency"}[m]); ax.get_legend().remove()
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="outside upper center")
    fc.legible(fig, 6.5 * 0.47)   # printed next to 5D
    fig.savefig(join(out_dir, "prestimulus_state.png")); plt.close(fig)


def main() -> None:
    args, save_root = fc.plot_args(__doc__, join("figures", "variance_structure"), **{
        "--from-csv": dict(action="store_true", help="reuse the saved tables and model fits (replot only)"),
        "--cores": dict(type=int, default=6, help="parallel model fits in R"),
        "--max-electrodes": dict(type=int, default=LMM_MAX_ELECTRODES, help="per subject and lobe, in the models"),
        "--recall": dict(action="store_true", help="4. the recall model (Fig. 6) instead of sections 1-3")})
    os.makedirs(args.out_dir, exist_ok=True)
    tdir = os.path.dirname(fc.table_path(join(args.out_dir, "x")))
    lobe_of = fc.load_burke_maps()
    files = {band: {f.name: f for f in fc.session_files(power_dir(save_root, BEH, band), "_power.pkl", None)}
             for band in ("alpha", "high_gamma")}
    names = sorted(fname for fname in files["high_gamma"] if fname in files["alpha"])

    if not args.from_csv:
        trial_rows, electrode_rows, recall_rows = [], [], []
        templates = electrode_templates(save_root)
        if args.recall:
            os.makedirs(join(tdir, "sme"), exist_ok=True)
        for fname in tqdm(names, desc="sessions"):
            hg_pkl, alpha_pkl = (fc.load_pickle(str(files[band][fname])) for band in ("high_gamma", "alpha"))
            sub, sess = str(hg_pkl["sid"][0]), str(hg_pkl["sid"])
            events = fc.load_events(fc.dfrow_from_sid(hg_pkl["sid"]), BEH)
            events = events[np.asarray(events.attrs["mask"], bool)]
            if len(events) != len(np.asarray(hg_pkl["trial_pow_hi"])):
                continue
            roi = fc.roi_of_reg_full(hg_pkl["reg_full"], lobe_of)
            lobe = np.array([r.split("-", 1)[1] if r else None for r in roi], dtype=object)
            use, kept = event_mask(events, hg_pkl, alpha_pkl)
            hg_pkl, alpha_pkl = (screened(pkl, use[:, None] & kept) for pkl in (hg_pkl, alpha_pkl))   # both windows
            curves, t = response(hg_pkl)   # (events, electrodes, time)
            alpha_resp, hg_resp = power_response(alpha_pkl), power_response(hg_pkl)   # mean over events: Cohen's d
            task = task_columns(events)
            is_resp = responsive(hg_pkl)
            if args.recall:
                usable = use[:, None] & kept
                latency, late = np.full(hg_resp.shape, np.nan), late_isi_power(hg_pkl)
                for c in np.flatnonzero(is_resp & (lobe != None)):  # noqa: E711
                    if usable[:, c].sum() >= 20:
                        latency[usable[:, c], c] = xcorr_latency(curves[usable[:, c], c], t, tmp=templates.get(f"{sub}|{hg_pkl['labels'][c]}"))[0]
                recall_rows.append(task[use].assign(subject=sub, session=sess, event=np.flatnonzero(use),
                                                    recalled=events["correct_recall"].to_numpy(float)[use]))
                in_lobe = lobe != None  # noqa: E711
                np.savez(join(tdir, "sme", fname.replace("_power.pkl", ".npz")), session=sess, subject=sub,
                         event=np.flatnonzero(use), lobe=lobe[in_lobe].astype(str),
                         **{k: v[use][:, in_lobe].astype(np.float32) for k, v in
                            (("event_power", hg_resp), ("latency", latency), ("late_isi", late))})
                continue
            sp, list_num = task["sp"].to_numpy(), task["list"].to_numpy()
            for c in np.flatnonzero(lobe != None):  # noqa: E711
                el = f"{sub}|{hg_pkl['labels'][c]}"
                ev_mask = use & np.isfinite(hg_resp[:, c]) & np.isfinite(alpha_resp[:, c])
                if ev_mask.sum() < 20:
                    continue
                lat = xcorr_latency(curves[ev_mask, c], t, tmp=templates.get(el))[0] if is_resp[c] else np.full(ev_mask.sum(), np.nan)
                subregion = hg_pkl["reg_full"][c]   # hemispheres pooled
                trial_rows.append(task[ev_mask].assign(subject=sub, electrode=el, session=sess, lobe=lobe[c],
                                                       region=subregion[2:] if subregion[:2] in ("L ", "R ") else subregion, event=np.flatnonzero(ev_mask), alpha=alpha_resp[ev_mask, c], high_gamma=hg_resp[ev_mask, c],
                                                       latency=lat))
                series = np.where(ev_mask, hg_resp[:, c], np.nan)   # 3. serial-position means out
                series = series - pd.Series(series).groupby(sp).transform("mean").to_numpy()
                electrode_rows.append({"r1": lag_r(series, sp, list_num, 1), "r2": lag_r(series, sp, list_num, 2),
                                       "subject": sub, "electrode": el, "session": sess, "lobe": lobe[c], "responsive": bool(is_resp[c]),
                                       "d_alpha": alpha_resp[ev_mask, c].mean(), "d_hg": hg_resp[ev_mask, c].mean()})
        if args.recall:
            pd.concat(recall_rows, ignore_index=True).to_csv(join(tdir, "behaviour.csv"), index=False)
        else:
            trials = pd.concat(trial_rows, ignore_index=True)
            print(f"[variance] {trials['subject'].nunique()} subjects, {trials['electrode'].nunique()} electrodes, "
                  f"{trials['session'].nunique()} sessions, {len(trials)} electrode-events")
            rng = np.random.default_rng(0)
            pick_electrodes = lambda d: {el for els in d.groupby(["subject", "lobe"])["electrode"].unique() for el in rng.permutation(els)[:args.max_electrodes]}
            keep_power = pick_electrodes(trials)
            keep_lat = pick_electrodes(trials[trials["latency"].notna()])   # responsive electrodes
            trials = trials[trials["electrode"].isin(keep_power | keep_lat)].assign(in_power=lambda d: d["electrode"].isin(keep_power))
            trials.loc[~trials["electrode"].isin(keep_lat), "latency"] = np.nan
            trials.to_csv(join(tdir, "trials.csv"), index=False)
            del trials
            pd.DataFrame(electrode_rows).to_csv(join(tdir, "electrode_sessions.csv"), index=False)
    if not args.from_csv:
        if args.recall:
            recall_model_table(tdir)
            recall_reliability(save_root, lobe_of).to_csv(join(tdir, "recall_reliability.csv"), index=False)
        subprocess.run(["Rscript", "mixed_models.R", "predict" if args.recall else "variance", tdir, str(args.cores)], check=True)
    if args.recall:
        recall_model_figure(tdir, args.out_dir)
        return state_figure(tdir, args.out_dir)
    el_sess = pd.read_csv(join(tdir, "electrode_sessions.csv"))
    comps = pd.read_csv(join(tdir, "components.csv"))
    comps["share"] = comps["var"] / comps.groupby(["lobe", "band"])["var"].transform("sum")
    cov = pd.read_csv(join(tdir, "components_cov.csv"))   # share covariances
    lobes = [lb for lb in fc.LOBES if lb in set(comps["lobe"])]

    # 1. variance components
    for name, bands in (("variance_components", ["high_gamma", "latency"]),):
        fig, axes = plt.subplots(1, len(bands), figsize=(6.5 * len(bands), 4.6), sharey=True, squeeze=False)
        axes = axes[0]
        for ax, (b, lab) in zip(axes, [(b, BANDS[b]) for b in bands]):
            shares = comps[comps["band"] == b].pivot(index="lobe", columns="term", values="share").reindex(lobes).fillna(0)
            left, below, borders = np.zeros(len(shares)), [], []
            for group, (terms, col) in GROUPS.items():
                width = shares.reindex(columns=terms, fill_value=0).sum(1).to_numpy()
                ax.barh(range(len(shares)), width, left=left, color=col, height=0.75, edgecolor="w", lw=1.5, label=group)
                for y, (seg_left, seg_width) in enumerate(zip(left, width)):
                    if seg_width >= 0.1:   # the label fits the segment at the printed size
                        ax.text(seg_left + seg_width / 2, y, f"{seg_width:.0%}", ha="center", va="center",
                                color="k" if col in ("#f2c12e", "#d9d9d9") else "w")
                left += width; below += terms
                if group != list(GROUPS)[-1]:
                    borders.append((left.copy(), list(below)))
            for border, terms in borders:   # 95% CI of each border (a cumulative share): sum of its terms' covariances
                for y, lobe in enumerate(shares.index):
                    c = cov[(cov["band"] == b) & (cov["lobe"] == lobe) & cov["term"].isin(terms) & cov["term2"].isin(terms)]
                    half = 1.96 * np.sqrt(max(c["cov"].sum(), 0))
                    lo, hi = max(border[y] - half, 0), min(border[y] + half, 1)
                    ax.barh(y, hi - lo, left=lo, height=0.75, color="k", alpha=0.25, lw=0)
            sizes = comps[comps["band"] == b].groupby("lobe")[["nsub", "nel"]].first().reindex(shares.index)
            for y, row in enumerate(sizes.itertuples()):
                ax.text(1.01, y, f"{row.nsub}/{row.nel}", va="center", color="0.35")
            ax.set_yticks(range(len(shares)), [f"$\\bf{{{l.capitalize()}}}$" for l in shares.index])
            ax.set_xlim(0, 1); ax.set_title(lab); ax.set_xlabel("Share of variance across events")
        axes[0].invert_yaxis()   # shared y: once for all panels
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=3 if len(bands) > 1 else 2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
        fc.legible(fig, 6.5)   # printed width in the paper (in)
        for k, ax in enumerate(axes):   # panel letters as the paper's \panel: bold Computer Modern, \Large at 11 pt (after legible)
            ax.text(-0.12, 1.02, "AB"[k], transform=ax.transAxes, fontsize=14.4 * fig.get_figwidth() / 6.5, family="cmb10",
                    ha="right", va="bottom")
        fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(join(args.out_dir, f"{name}.png")); plt.close(fig)

    # 2. alpha vs high gamma
    el_d = el_sess.groupby(["subject", "lobe", "electrode"], as_index=False)[["d_alpha", "d_hg"]].mean()
    r_els = pd.DataFrame([{"subject": s_, "lobe": lb, "r": np.corrcoef(sub_df["d_alpha"], sub_df["d_hg"])[0, 1],
                           "r_abs": np.corrcoef(sub_df["d_alpha"].abs(), sub_df["d_hg"].abs())[0, 1]}
                          for (s_, lb), sub_df in el_d.groupby(["subject", "lobe"]) if len(sub_df) >= 5])
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")   # mean +/- SEM of r across subjects
    r_stats = {lab: fc.roi_stats(r_els.assign(sub=r_els["subject"], roi="B-" + r_els["lobe"], r=r_els[col]), "r")
               for col, lab in (("r", "Signed Cohen's d"), ("r_abs", "|Cohen's d|"))}
    pd.concat([t.assign(measure=lab) for lab, t in r_stats.items()]).to_csv(join(tdir, "alpha_hg_coupling_r_stats.csv"), index=False)
    fc.roi_dot_panel(ax, r_stats, "r (alpha vs high-gamma response)")
    fc.legible(fig, 6.5 * 0.75)
    fig.savefig(join(args.out_dir, "alpha_hg_across_electrodes.png")); plt.close(fig)

    # 3. carry-over: sessions -> electrode -> subject x lobe
    by_lobe = el_sess[el_sess["responsive"]].groupby(["subject", "lobe", "electrode"]).mean(numeric_only=True).groupby(["subject", "lobe"]).mean().reset_index()
    by_lobe = by_lobe.rename(columns={"subject": "sub"}).assign(roi=lambda d: "B-" + d["lobe"])
    by_lobe["d12"] = by_lobe["r1"] - by_lobe["r2"]
    carry_stats = pd.concat([fc.roi_stats(by_lobe, m).assign(measure=f"{m}_high_gamma") for m in ("r1", "r2", "d12")])
    carry_stats.to_csv(join(tdir, "carryover_stats.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n[variance components, % of single-event variance]\n",
          (comps.pivot_table(index=["band", "term"], columns="lobe", values="share") * 100)[lobes].round(2).to_string())
    print("\n[alpha-hg r across electrodes, subjects' mean]\n",
          pd.concat([t.assign(measure=lab) for lab, t in r_stats.items()])[["measure", "roi", "n_subjects", "mean", "q"]].round(3).to_string(index=False))
    print("\n[carry-over]\n", carry_stats[["measure", "roi", "n_subjects", "mean", "sem", "q"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
