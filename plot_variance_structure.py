"""plot_variance_structure.py -- where the event response varies.

Reads compute.py's power pickles (alpha, high gamma). Every figure's rules (event_mask, imported by the other plot
scripts): scored lists, serial position 2 on (position 1 follows the countdown, with no ISI before it), outlier
events dropped per electrode (whole-clip high-gamma peak, log event high-gamma or alpha power > OUTLIER_MAD x MAD).
Power: the event's power minus the session's mean ISI power, over the pooled SD of Cohen's d (its mean over events
is Cohen's d; both constants from all the session's events). Latency: cross-correlation (xcorr_latency).

  1. Variance components (mixed_models.R variance): DeHaan 2026 ch. 3's random intercepts (word, serial
     position, list, subject, subject:word, session, subject:serial position, list:serial position, list in
     session, session:serial position), plus region, electrode, electrode in session and the event shared by a
     lobe's electrodes; residual: electrode and event. Every electrode (--max-electrodes M: at most M random
     electrodes per subject and lobe, seed 0; refit: --refit). Stacked shares per lobe, high-gamma power (A) and latency (B)
     in one figure with one legend (alpha is fitted, not drawn);
     shaded: 95% CI of each border (delta method).
  2. Alpha vs high gamma: per subject r across electrodes of Cohen's d and of |Cohen's d|; per lobe, subjects' mean
     Fisher z vs 0, BH-FDR over lobes. Prevalence: paired t (Δ word) over events per electrode, BH-FDR 0.05.
     Noise ceilings (Aims 1-2): per subject x lobe (>= 2 electrodes), serial-position and list means out within
     electrode-session, electrodes split into random halves, event means per half; reliability = r between halves,
     cross r = mean r of one measure in a half with the other in the other half, corrected r = mean cross r /
     sqrt(mean reliabilities); alpha vs high-gamma power, high-gamma power vs latency.
  3. Carry-over (responsive electrodes): per electrode-session, serial-position means out, r between each event's response and the one
     1 / 2 events back in the same list; r with the previous event after long - short ISIs (session median).
     Sessions -> electrode -> subject x lobe; t vs 0, BH-FDR over lobes (fc.roi_stats).
  4. --single (check, not in the proposal): the section 1 model within single subjects (mixed_models.R single), occipital,
     subjects with >= 5 electrodes and >= 2 sessions, all their electrodes; shares of the group model's occipital
     row, the mean single subject and the subject with the most electrodes x sessions. Sections 1-3 skipped.
  5. --recall (check, not in the proposal): DeHaan 2026 ch. 3.4.9's subsequent memory effect on high-gamma power during the
     event and during the ISI before it (in the power units above) and latency (ms, responsive electrodes); per
     electrode-session, measure ~ recalled (standard) and ~ recalled + predicted recall (adjusted; mixed_models.R
     recall: his behavioural model). Coefficients averaged per subject and region; t vs 0 across subjects, BH-FDR
     over regions. Sections 1-3 skipped. (Word length / frequency contrasts, Fig. 4A: plot_timing.py.)
  6. --recall (proposal Fig. 4; responsive electrodes): recall predicted per region (mixed_models.R predict; logistic, DeHaan's 10 task
     terms) from the event's high-gamma power, its latency, the ISI length before it and the previous event's power,
     then the same plus word length and frequency (English sessions); every predictor z-scored within session and
     region (log-odds per SD). ISI power is left out: it carries the previous event's offset response. Corrected for
     measurement noise: power and latency estimates (and SEs) over the square root of their split-half reliability
     (recall_reliability; Spearman's correction: log-odds per SD of the region's state).
-> figures/variance_structure/*.png (tables and model fits: results/variance_structure/)

    python plot_variance_structure.py [--from-csv] [--refit] [--cores C] [--max-electrodes M]
    python plot_variance_structure.py --single --max-electrodes 100000 --out-dir figures/single_subject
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
from compute import _blank_before, power_dir
from plot_latency import PEAK_WIN_MS, half_max, response, responsive

BEH = "word_on"
OUTLIER_MAD = 10
LMM_MAX_ELECTRODES = None   # every electrode (a number: at most that many random electrodes per subject and lobe)
SP_RANGE = (2, np.inf)   # every position but the first (FR1 / catFR1 lists of 12 words, pyFR 15)
BANDS = {"alpha": "Alpha power", "high_gamma": "High-gamma power", "latency": "High-gamma latency\n(responsive electrodes)"}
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
    SP_RANGE; not an outlier of its electrode (robust_ok)."""
    in_task = (events["trial"].to_numpy(float) >= 1) & events["serialpos"].between(*SP_RANGE).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        kept = (robust_ok(np.nanmax(np.abs(response(hg_pkl)[0]), -1)) & robust_ok(np.log(np.asarray(hg_pkl["trial_pow_hi"], float)))
                & robust_ok(np.log(np.asarray(alpha_pkl["trial_pow_hi"], float))))
    return in_task, kept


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
            yield pkls, in_task[:, None] & kept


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


def power_response(pkl: dict) -> np.ndarray:
    """(events, electrodes) event power minus the session's mean ISI power, over the pooled SD of Cohen's d."""
    on, off = np.asarray(pkl["trial_pow_hi"], float), np.asarray(pkl["trial_pow_lo"], float)
    return (on - off.mean(0)) / pooled_sd(on, off)


def pooled_sd(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """(electrodes,) the pooled SD of helper.cohens_d."""
    return np.sqrt(((len(hi) - 1) * hi.var(0, ddof=1) + (len(lo) - 1) * lo.var(0, ddof=1)) / (len(hi) + len(lo) - 2))


def lag_r(v: np.ndarray, sp: np.ndarray, lst: np.ndarray, lag: int, cur: np.ndarray | None = None) -> float:
    """r between each event's value and the value `lag` words earlier in the same list (current events
    restricted to `cur`); NaN below 10 pairs."""
    now, earlier = v[lag:], v[:-lag]
    paired = (lst[lag:] == lst[:-lag]) & (sp[lag:] == sp[:-lag] + lag) & np.isfinite(now) & np.isfinite(earlier)
    if cur is not None:
        paired &= cur[lag:]
    return np.corrcoef(now[paired], earlier[paired])[0, 1] if paired.sum() >= 10 else np.nan


def xcorr_latency(x: np.ndarray, t: np.ndarray, max_lag_ms: float = 200,
                  tmp: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(latency, best r) per event by cross-correlation (Woody 1967): the electrode's average curve (template, zero
    before word onset) slid over each event's curve within PEAK_WIN_MS (the word-on window); latency = template half-max latency + the lag
    of the best Pearson r (all events kept; best r saved for cutoff checks); NaN where the template has no half-max.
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


def task_columns(w: pd.DataFrame, blank: np.ndarray) -> pd.DataFrame:
    """Per event: serial position, list, word, blank length (z within session; NaN where it cannot be
    measured: session median)."""
    list_num = w["trial"].to_numpy(float)
    blank_filled = np.where(np.isfinite(blank), blank, np.nanmedian(blank))
    item = w["item_name"] if "item_name" in w else w["item"]
    return pd.DataFrame({"sp": w["serialpos"].to_numpy(int), "list": list_num.astype(int),
                         "item": item.astype(str).str.upper().to_numpy(),
                         "blank_z": (blank_filled - blank_filled.mean()) / (blank_filled.std() or 1)})


SME_MEASURES = {"event_power": "Event high-gamma power\n(Cohen's d units)", "isi_power": "ISI high-gamma power\n(Cohen's d units)",
                "latency": "Latency (ms)"}
# Fig. 4 contrasts: two kinds of words, x tick label; recalled = adjusted SME, word features = session median split
# (frequency as rare - frequent)
CONTRASTS = {"recalled": "Recalled −\nnot recalled", "length": "Long −\nshort", "frequency": "Rare −\nfrequent"}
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


def recall_sme_figure(tdir: str, out_dir: str) -> None:
    """5. Per electrode-session OLS of each measure on recalled (standard SME) and on recalled + predicted recall
    (adjusted SME). Per subject and region mean over electrode-sessions; t vs 0, BH-FDR over regions. A check, not in
    the proposal (the word contrasts, Fig. 4A: plot_timing.py)."""
    words = pd.read_csv(join(tdir, "behaviour.csv")).merge(pd.read_csv(join(tdir, "recall_phat.csv")), on=["session", "event"])
    words_by_session = {sess: w.set_index("event") for sess, w in words.groupby("session")}
    rows = []
    for path in tqdm(sorted(glob.glob(join(tdir, "sme", "*.npz"))), desc="SME"):
        arrays = np.load(path)
        if str(arrays["session"]) not in words_by_session:   # its experiment's behavioural model did not fit
            continue
        session_words = words_by_session[str(arrays["session"])].reindex(arrays["event"])
        recalled, predicted = session_words["recalled"].to_numpy(), session_words["phat"].to_numpy()
        for measure in SME_MEASURES:
            for c, lobe in enumerate(arrays["lobe"]):
                if not np.isfinite(arrays["latency"][:, c]).any():   # responsive electrodes (those given a latency)
                    continue
                values = arrays[measure][:, c]; finite = np.isfinite(values) & np.isfinite(recalled)
                if finite.sum() < 20 or recalled[finite].std() == 0:
                    continue
                ones = np.ones(finite.sum())
                row = {"sub": str(arrays["subject"]), "roi": f"B-{lobe}", "measure": measure,
                       "standard": np.linalg.lstsq(np.c_[ones, recalled[finite]], values[finite], rcond=None)[0][1],
                       "recalled": np.linalg.lstsq(np.c_[ones, recalled[finite], predicted[finite]], values[finite], rcond=None)[0][1]}
                rows.append(row)
    per_subject = pd.DataFrame(rows).groupby(["sub", "roi", "measure"], as_index=False)[["standard", "recalled"]].mean()
    stats = pd.concat([fc.roi_stats(per_subject[per_subject["measure"] == m].dropna(subset=[k]), k).assign(measure=m, contrast=k)
                       for k in ("standard", "recalled") for m in SME_MEASURES], ignore_index=True)
    per_subject.to_csv(join(tdir, "sme_subjects.csv"), index=False); stats.to_csv(join(tdir, "sme_stats.csv"), index=False)
    print(stats[["contrast", "measure", "roi", "n_subjects", "mean", "sem", "q"]].round(4).to_string(index=False))
    # one panel per measure, the contrasts as x categories; mean +/- SEM dots as 3B
    fig, axes = plt.subplots(1, len(SME_MEASURES), figsize=(13, 3.6), layout="constrained")
    for ax, (m, label) in zip(axes, SME_MEASURES.items()):
        fc.roi_dot_panel(ax, {CONTRASTS["recalled"]: stats[(stats["contrast"] == "recalled") & (stats["measure"] == m)]}, label)
        if ax is not axes[0]:
            ax.get_legend().remove()
    fig.savefig(join(out_dir, "recall_sme.png")); plt.close(fig)


# Fig. 4 recall model: predictor -> x tick label; the brain model, then the same + the word's own features
PREDICTORS = {"event_power": "Event\npower", "latency": "Latency", "isi_length": "ISI\nlength",
              "prev_power": "Previous\nevent", "word_length": "Word\nlength", "word_frequency": "Word\nfrequency"}
RECALL_MODELS = {"brain": list(PREDICTORS)[:4], "word": list(PREDICTORS)}


def recall_model_table(tdir: str) -> None:
    """6. Per word event x region: high-gamma power during the event and its latency averaged over the region's
    responsive electrodes (those given a latency), the previous event's power (same list), ISI length, and word length
    and frequency (English sessions); each z-scored within session and region -> recall_model.csv (mixed_models.R
    predict)."""
    words = pd.read_csv(join(tdir, "behaviour.csv"))
    words = words.join(word_norms(words["item"]), on="item").rename(columns={"length": "word_length", "frequency": "word_frequency",
                                                                          "blank_z": "isi_length"})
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
                                              latency=np.nanmean(arrays["latency"][:, in_lobe], 1))
            previous = region.set_index(["list", "sp"])["event_power"]
            region["prev_power"] = previous.reindex(pd.MultiIndex.from_arrays([region["list"], region["sp"] - 1])).to_numpy()
            rows.append(region)
    table = pd.concat(rows, ignore_index=True).dropna(subset=["recalled", *RECALL_MODELS["brain"]])
    for c in PREDICTORS:
        table[c] = table.groupby(["session", "lobe"])[c].transform(lambda v: (v - v.mean()) / v.std())
    table.to_csv(join(tdir, "recall_model.csv"), index=False)
    print(table.groupby("lobe").agg(rows=("recalled", "size"), subjects=("subject", "nunique")).to_string())


def recall_reliability(save_root: str, lobe_of: dict) -> pd.DataFrame:
    """6. Reliability of the recall predictors (region means over responsive electrodes): per session x lobe
    (>= 2 electrodes), electrodes split into random halves (seed 0), serial-position and list means out; r between the
    halves' event power, latency (mean of the electrodes' latencies, the predictor) and region latency (the half's mean
    curve against the mean of its electrodes' templates). Per lobe: mean r over subjects, Spearman-Brown to the whole
    region (rel)."""
    templates, rng, rows = electrode_templates(save_root), np.random.default_rng(0), []
    for pkls, usable in usable_sessions(save_root):
        p = pkls["high_gamma"]; sub = str(p["sid"][0])
        task = session_events(p)[["serialpos", "trial"]].to_numpy()
        lobe = np.array([r.split("-", 1)[1] if r else None for r in fc.roi_of_reg_full(p["reg_full"], lobe_of)], dtype=object)
        curves, t = response(p); curves[~usable] = np.nan
        power = np.where(usable, power_response(p), np.nan)
        latency, tmp = np.full(power.shape, np.nan), {}
        for c in np.flatnonzero(responsive(p) & (lobe != None) & (usable.sum(0) >= 20)):  # noqa: E711
            tmp[c] = templates.get(f"{sub}|{p['labels'][c]}")
            latency[usable[:, c], c] = xcorr_latency(curves[usable[:, c], c], t, tmp=tmp[c])[0]
        for lb in sorted(set(lobe[list(tmp)])):   # sorted: the same random halves on every run
            els = [c for c in tmp if lobe[c] == lb and np.isfinite(latency[:, c]).any()]
            if len(els) < 2:
                continue
            halves = {}
            for h, cs in enumerate(np.array_split(rng.permutation(els), 2)):
                with np.errstate(all="ignore"):
                    curve = np.nanmean(curves[:, cs], 1); ok = np.isfinite(curve).all(1)
                    region = np.full(len(curve), np.nan)
                    region[ok] = xcorr_latency(curve[ok], t, tmp=np.mean([tmp[c] for c in cs], 0))[0]
                    halves[h] = pd.DataFrame({"event_power": np.nanmean(power[:, cs], 1), "latency": np.nanmean(latency[:, cs], 1),
                                              "region_latency": region, "sp": task[:, 0], "list": task[:, 1]})
            for m in ("event_power", "latency", "region_latency"):
                a, b = (d[m] - d.groupby("sp")[m].transform("mean") for d in (halves[0], halves[1]))
                a, b = (v - v.groupby(halves[0]["list"]).transform("mean") for v in (a, b))
                ok = a.notna() & b.notna()
                if ok.sum() >= 50:
                    rows.append({"subject": sub, "lobe": lb, "measure": m, "r": np.corrcoef(a[ok], b[ok])[0, 1]})
    per_subject = pd.DataFrame(rows).groupby(["lobe", "measure", "subject"])["r"].mean()
    out = per_subject.groupby(["lobe", "measure"]).agg(r_half="mean", sem_half="sem", n_subjects="size").reset_index()
    return out.assign(rel=lambda d: 2 * d["r_half"] / (1 + d["r_half"]),   # SEM through Spearman-Brown (delta method)
                      rel_sem=lambda d: d["sem_half"] * 2 / (1 + d["r_half"]) ** 2)


def recall_model_figure(tdir: str, out_dir: str) -> None:
    """6. Fig. 6 (recall_model.png): A, log-odds of recall per SD of each predictor of the brain model (word identity and
    task controlling for the item and task terms), per region, corrected for measurement noise (estimate +/- SE over
    the square root of the reliability; Wald z on the observed estimate, BH-FDR over regions); B, the reliability of power and latency
    (mean +/- SEM over subjects). The word model (+ word length and frequency) is a supplement check, in
    recall_model_stats.csv."""
    fixed = pd.read_csv(join(tdir, "recall_model_fixed.csv")).query("term != '(Intercept)'")
    fixed["p"] = 2 * tdist.sf(np.abs(fixed["est"] / fixed["se"]), np.inf)
    fixed["q"] = fixed.groupby(["model", "term"])["p"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
    fixed = fixed.assign(roi="B-" + fixed["lobe"], mean=fixed["est"], sem=fixed["se"])
    rel = pd.read_csv(join(tdir, "recall_reliability.csv")).set_index(["lobe", "measure"])["rel"]   # measurement noise
    fixed["rel"] = [rel.get((lb, {"prev_power": "event_power"}.get(k, k)), 1.0) for lb, k in zip(fixed["lobe"], fixed["term"])]
    fixed = fixed.assign(est_corrected=fixed["est"] / np.sqrt(fixed["rel"]), se_corrected=fixed["se"] / np.sqrt(fixed["rel"]))   # per SD of the region's state
    fixed.to_csv(join(tdir, "recall_model_stats.csv"), index=False)
    print(fixed[["model", "term", "lobe", "nsub", "est", "se", "q"]].round(4).to_string(index=False))
    reliability = pd.read_csv(join(tdir, "recall_reliability.csv")).assign(roi=lambda d: "B-" + d["lobe"], mean=lambda d: d["rel"],
                                                                          sem=lambda d: d["rel_sem"], q=np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), width_ratios=(2.4, 1), layout="constrained")
    brain = fixed[fixed["model"] == "brain"].assign(mean=lambda d: d["est_corrected"], sem=lambda d: d["se_corrected"])
    fc.roi_dot_panel(axes[0], {PREDICTORS[k]: brain[brain["term"] == k] for k in RECALL_MODELS["brain"]}, "Log-odds of recall per SD")
    fc.roi_dot_panel(axes[1], {PREDICTORS[k]: reliability[reliability["measure"] == k] for k in ("event_power", "latency")}, "Reliability")
    axes[1].set_ylim(0, 1)
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes:
        ax.get_legend().remove()
    fig.legend(handles, labels, ncol=6, loc="outside upper center", handletextpad=0.1, columnspacing=0.8)
    fc.legible(fig, 6.5)
    for k, ax in enumerate(axes):   # panel letters as the proposal's \panel (after legible)
        ax.text(-0.12, 1.02, "AB"[k], transform=ax.transAxes, fontsize=14.4 * fig.get_figwidth() / 6.5, family="cmb10",
                ha="right", va="bottom")
    fig.savefig(join(out_dir, "recall_model.png")); plt.close(fig)


def single_subject_figure(tdir: str, out_dir: str) -> None:
    """4. Occipital shares as stacked bars: group model (Fig. 1B's occipital row), mean single subject, example."""
    single = pd.read_csv(join(tdir, "components_single.csv"))
    single["share"] = single["var"] / single.groupby(["subject", "band"])["var"].transform("sum")
    info = single.groupby("subject")[["nel", "nses"]].first()
    example = (info["nel"] * info["nses"]).idxmax()
    group = pd.read_csv(join(os.path.dirname(fc.table_path(join(os.path.dirname(out_dir), "variance_structure", "x"))), "components.csv"))
    group = group[group["lobe"] == "occipital"].assign(share=lambda d: d["var"] / d.groupby("band")["var"].transform("sum"))
    rows = {"Group model": lambda band: group[group["band"] == band].set_index("term")["share"],
            f"Single subjects\n(mean of {single['subject'].nunique()})":
                lambda band: single[single["band"] == band].pivot_table(index="subject", columns="term", values="share").fillna(0).mean(),
            f"Example subject\n({info.loc[example, 'nel']} el., {info.loc[example, 'nses']} sessions)":
                lambda band: single[(single["band"] == band) & (single["subject"] == example)].set_index("term")["share"]}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, band in zip(axes, ("alpha", "high_gamma")):
        for y, shares_of in enumerate(rows.values()):
            shares, left = shares_of(band), 0.0
            for group_name, (terms, col) in GROUPS.items():
                width = float(shares.reindex(terms).fillna(0).sum())
                ax.barh(y, width, left=left, color=col, height=0.75, edgecolor="w", lw=1.5, label=group_name if y == 0 else None)
                if width >= 0.1:   # the label fits the segment at the printed size
                    ax.text(left + width / 2, y, f"{width:.0%}", ha="center", va="center",
                            color="k" if col in ("#f2c12e", "#d9d9d9") else "w")
                left += width
        ax.set_yticks(range(len(rows)), list(rows)); ax.set_xlim(0, 1)
        ax.set_title(f"{BANDS[band]}, occipital"); ax.set_xlabel("Share of variance across events")
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fc.legible(fig, 6.5 * 0.8)   # printed width in the proposal (in)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(join(out_dir, "single_subject_shares.png"))
    print("[single] example subject", example, info.loc[example].to_dict())


def noise_ceilings(trials_csv: str) -> pd.DataFrame:
    """2. Split-half reliability, cross r and noise-corrected r of measure pairs, per lobe (cross r vs 0: t across
    subjects, BH-FDR over lobes)."""
    pairs = (("alpha", "high_gamma", "in_power"), ("high_gamma", "latency", "latency"))
    t = pd.read_csv(trials_csv, usecols=["subject", "electrode", "session", "event", "sp", "list", "lobe", "alpha",
                                         "high_gamma", "latency", "in_power"])
    for c in ("alpha", "high_gamma", "latency"):
        for k in ("sp", "list"):
            t[c] = t[c] - t.groupby(["electrode", "session", k])[c].transform("mean")
    rng, rows = np.random.default_rng(0), []
    for m1, m2, sel in pairs:
        pair_trials = t[(t[sel] if sel == "in_power" else t[sel].notna()) & t[m1].notna() & t[m2].notna()]
        for (sub, lb), d in pair_trials.groupby(["subject", "lobe"]):
            electrodes = rng.permutation(d["electrode"].unique())
            if len(electrodes) < 2:
                continue
            half = {e: i for i, chunk in enumerate(np.array_split(electrodes, 2)) for e in chunk}
            m = d.assign(h=d["electrode"].map(half)).groupby(["session", "event", "h"])[[m1, m2]].mean().unstack("h").dropna()
            if len(m) < 50:
                continue
            r = lambda a, b: np.corrcoef(m[a], m[b])[0, 1]
            rows.append({"pair": f"{m1} vs {m2}", "roi": f"B-{lb}", "sub": sub, "rel1": r((m1, 0), (m1, 1)),
                         "rel2": r((m2, 0), (m2, 1)), "cross": (r((m1, 0), (m2, 1)) + r((m2, 0), (m1, 1))) / 2})
    rows = pd.DataFrame(rows)
    out = []
    for pair, d in rows.groupby("pair"):
        stats = fc.roi_stats(d, "cross").set_index("roi")[["n_subjects", "mean", "q"]].rename(columns={"mean": "cross"})
        rel = d.groupby("roi")[["rel1", "rel2"]].mean()
        out.append(stats.join(rel).assign(pair=pair, corrected=lambda g: g["cross"] / np.sqrt(g["rel1"].clip(lower=1e-3) * g["rel2"].clip(lower=1e-3))))
    return pd.concat(out).reset_index().set_index(["pair", "roi"])


def main() -> None:
    args, save_root = fc.plot_args(__doc__, join("figures", "variance_structure"), **{
        "--from-csv": dict(action="store_true", help="reuse the saved tables and model fits"),
        "--refit": dict(action="store_true", help="refit the single-event mixed models"),
        "--cores": dict(type=int, default=6, help="parallel model fits in R"),
        "--max-electrodes": dict(type=int, default=LMM_MAX_ELECTRODES, help="per subject and lobe, in the models"),
        "--single": dict(action="store_true", help="4. single-subject fits (check) instead of sections 1-3"),
        "--recall": dict(action="store_true", help="5. subsequent memory effect (Fig. 4) instead of sections 1-3")})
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
            blank = _blank_before(events)[np.asarray(events.attrs["mask"], bool)]   # on all words: position 2 follows position 1
            events = events[np.asarray(events.attrs["mask"], bool)]
            if len(events) != len(np.asarray(hg_pkl["trial_pow_hi"])):
                continue
            roi = fc.roi_of_reg_full(hg_pkl["reg_full"], lobe_of)
            lobe = np.array([r.split("-", 1)[1] if r else None for r in roi], dtype=object)
            curves, t = response(hg_pkl)   # (events, electrodes, time)
            alpha_resp, hg_resp = power_response(alpha_pkl), power_response(hg_pkl)   # mean over events: Cohen's d
            pow_on, pow_off = {}, {}
            for k, pkl in (("a", alpha_pkl), ("g", hg_pkl)):
                pow_on[k], pow_off[k] = np.asarray(pkl["trial_pow_hi"], float), np.asarray(pkl["trial_pow_lo"], float)
            sd_hg = pooled_sd(pow_on["g"], pow_off["g"])
            alpha_diff, hg_diff = (pow_on["a"] - pow_off["a"]) / pooled_sd(pow_on["a"], pow_off["a"]), (pow_on["g"] - pow_off["g"]) / sd_hg   # event - ISI, same event
            use, kept = event_mask(events, hg_pkl, alpha_pkl)
            curves[~kept] = np.nan; alpha_resp[~kept] = np.nan; hg_resp[~kept] = np.nan
            task = task_columns(events, blank)
            is_resp = responsive(hg_pkl)
            if args.recall:
                usable = use[:, None] & kept
                isi_power = np.where(usable, (pow_off["g"] - pow_off["g"].mean(0)) / sd_hg, np.nan)
                latency = np.full(hg_resp.shape, np.nan)
                for c in np.flatnonzero(is_resp & (lobe != None)):  # noqa: E711
                    if usable[:, c].sum() >= 20:
                        latency[usable[:, c], c] = xcorr_latency(curves[usable[:, c], c], t, tmp=templates.get(f"{sub}|{hg_pkl['labels'][c]}"))[0]
                recall_rows.append(task[use].assign(subject=sub, session=sess, experiment=str(hg_pkl["sid"][1]),
                                                    event=np.flatnonzero(use),
                                                    recalled=events["correct_recall"].to_numpy(float)[use]))
                in_lobe = lobe != None  # noqa: E711
                np.savez(join(tdir, "sme", fname.replace("_power.pkl", ".npz")), session=sess, subject=sub,
                         event=np.flatnonzero(use), lobe=lobe[in_lobe].astype(str),
                         **{k: v[use][:, in_lobe].astype(np.float32) for k, v in
                            (("event_power", hg_resp), ("isi_power", isi_power), ("latency", latency))})
                continue
            sp, list_num = task["sp"].to_numpy(), task["list"].to_numpy()
            long_blank = blank > np.nanmedian(blank); short_blank = blank < np.nanmedian(blank)   # split as plot_timing
            for c in np.flatnonzero(lobe != None):  # noqa: E711
                el = f"{sub}|{hg_pkl['labels'][c]}"
                ev_mask = use & np.isfinite(hg_resp[:, c]) & np.isfinite(alpha_resp[:, c])
                if ev_mask.sum() < 20:
                    continue
                lat, r_xc = xcorr_latency(curves[ev_mask, c], t, tmp=templates.get(el)) if is_resp[c] else (np.full(ev_mask.sum(), np.nan),) * 2
                subregion = hg_pkl["reg_full"][c]   # hemispheres pooled
                trial_rows.append(task[ev_mask].assign(subject=sub, electrode=el, session=sess, lobe=lobe[c],
                                                       region=subregion[2:] if subregion[:2] in ("L ", "R ") else subregion, event=np.flatnonzero(ev_mask), alpha=alpha_resp[ev_mask, c], high_gamma=hg_resp[ev_mask, c],
                                                       latency=lat, xc_r=r_xc))
                corrs = {}   # 3. serial-position means out
                for k, series in (("alpha", alpha_resp[:, c]), ("high_gamma", hg_resp[:, c])):
                    series = np.where(ev_mask, series, np.nan)
                    series = series - pd.Series(series).groupby(sp).transform("mean").to_numpy()
                    corrs.update({f"r1_{k}": lag_r(series, sp, list_num, 1), f"r2_{k}": lag_r(series, sp, list_num, 2),
                                  f"r1long_{k}": lag_r(series, sp, list_num, 1, long_blank), f"r1short_{k}": lag_r(series, sp, list_num, 1, short_blank)})
                electrode_rows.append({**corrs, "subject": sub, "electrode": el, "session": sess, "lobe": lobe[c], "responsive": bool(is_resp[c]),
                                       "d_alpha": alpha_resp[ev_mask, c].mean(), "d_hg": hg_resp[ev_mask, c].mean(), "n": ev_mask.sum(),
                                       "pa_sum": alpha_diff[ev_mask, c].sum(), "pa_sq": (alpha_diff[ev_mask, c] ** 2).sum(),
                                       "pg_sum": hg_diff[ev_mask, c].sum(), "pg_sq": (hg_diff[ev_mask, c] ** 2).sum()})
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
    if args.recall and (args.refit or not os.path.exists(join(tdir, "recall_model.csv"))):
        recall_model_table(tdir)
    if args.recall and not os.path.exists(join(tdir, "recall_reliability.csv")):
        recall_reliability(save_root, lobe_of).to_csv(join(tdir, "recall_reliability.csv"), index=False)
    for mode, out in ((("single", "components_single.csv"),) if args.single else
                      (("recall", "recall_phat.csv"), ("predict", "recall_model_fixed.csv")) if args.recall else
                      (("variance", "components.csv"),)):
        if args.refit or not os.path.exists(join(tdir, out)):
            subprocess.run(["Rscript", "mixed_models.R", mode, tdir, str(args.cores)], check=True)
    if args.single:
        return single_subject_figure(tdir, args.out_dir)
    if args.recall:
        recall_sme_figure(tdir, args.out_dir)
        return recall_model_figure(tdir, args.out_dir)
    el_sess = pd.read_csv(join(tdir, "electrode_sessions.csv"))
    comps = pd.read_csv(join(tdir, "components.csv"))
    comps["share"] = comps["var"] / comps.groupby(["lobe", "band"])["var"].transform("sum")
    cov_csv = join(tdir, "components_cov.csv")   # share covariances (fits before 2026-12: none, no CI bands)
    cov = pd.read_csv(cov_csv) if os.path.exists(cov_csv) else pd.DataFrame(columns=["term", "term2", "cov", "lobe", "band"])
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
        fc.legible(fig, 6.5)   # printed width in the proposal (in)
        for k, ax in enumerate(axes):   # panel letters as the proposal's \panel: bold Computer Modern, \Large at 11 pt (after legible)
            ax.text(-0.12, 1.02, "AB"[k], transform=ax.transAxes, fontsize=14.4 * fig.get_figwidth() / 6.5, family="cmb10",
                    ha="right", va="bottom")
        fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(join(args.out_dir, f"{name}.png")); plt.close(fig)

    # 2. alpha vs high gamma
    el_d = el_sess.groupby(["subject", "lobe", "electrode"], as_index=False)[["d_alpha", "d_hg"]].mean()
    r_els = pd.DataFrame([{"subject": s_, "lobe": lb, "r": np.corrcoef(sub_df["d_alpha"], sub_df["d_hg"])[0, 1],
                           "r_abs": np.corrcoef(sub_df["d_alpha"].abs(), sub_df["d_hg"].abs())[0, 1]}
                          for (s_, lb), sub_df in el_d.groupby(["subject", "lobe"]) if len(sub_df) >= 5])
    measures = {"across electrodes": r_els, "across electrodes, magnitude": r_els.assign(r=r_els["r_abs"])}
    coupling = pd.concat([fc.roi_stats(r_table.assign(sub=r_table["subject"], roi="B-" + r_table["lobe"],
                                                      z=np.arctanh(r_table["r"].clip(-0.999, 0.999))), "z").assign(measure=k)
                          for k, r_table in measures.items()], ignore_index=True)
    coupling["lobe"] = coupling["roi"].str[2:]; coupling["r"] = np.tanh(coupling["mean"])
    coupling.to_csv(join(tdir, "alpha_hg_coupling_stats.csv"), index=False)
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")   # mean +/- SEM of r across subjects (as Fig. 4)
    r_stats = {lab: fc.roi_stats(measures[measure].assign(sub=measures[measure]["subject"], roi="B-" + measures[measure]["lobe"]), "r")
               for measure, lab in (("across electrodes", "Signed Cohen's d"), ("across electrodes, magnitude", "|Cohen's d|"))}
    pd.concat([t.assign(measure=lab) for lab, t in r_stats.items()]).to_csv(join(tdir, "alpha_hg_coupling_r_stats.csv"), index=False)
    fc.roi_dot_panel(ax, r_stats, "r (alpha vs high-gamma response)")
    fc.legible(fig, 6.5 * 0.75)
    fig.savefig(join(args.out_dir, "alpha_hg_across_electrodes.png")); plt.close(fig)
    paired_t = el_sess.groupby(["lobe", "electrode"], as_index=False)[["n", "pa_sum", "pa_sq", "pg_sum", "pg_sq"]].sum()
    for k, sm, sq in (("alpha", "pa_sum", "pa_sq"), ("high_gamma", "pg_sum", "pg_sq")):
        tval = (paired_t[sm] / paired_t["n"]) / np.sqrt((paired_t[sq] - paired_t[sm] ** 2 / paired_t["n"]) / (paired_t["n"] - 1) / paired_t["n"])
        q = multipletests(2 * tdist.sf(np.abs(tval), paired_t["n"] - 1), method="fdr_bh")[1]
        paired_t[k] = np.where(q >= 0.05, "none", np.where(tval > 0, "up", "down"))
    prevalence = paired_t.groupby("lobe").apply(lambda d: pd.Series({
        "n": len(d), "neither": ((d["alpha"] == "none") & (d["high_gamma"] == "none")).mean(),
        "alpha_only": ((d["alpha"] != "none") & (d["high_gamma"] == "none")).mean(),
        "hg_only": ((d["alpha"] == "none") & (d["high_gamma"] != "none")).mean(),
        "both": ((d["alpha"] != "none") & (d["high_gamma"] != "none")).mean()}), include_groups=False)
    prevalence.to_csv(join(tdir, "prevalence.csv"))
    ceilings = noise_ceilings(join(tdir, "trials.csv"))
    ceilings.to_csv(join(tdir, "noise_ceilings.csv"))

    # 3. carry-over: sessions -> electrode -> subject x lobe
    by_lobe = el_sess[el_sess["responsive"]].groupby(["subject", "lobe", "electrode"]).mean(numeric_only=True).groupby(["subject", "lobe"]).mean().reset_index()
    by_lobe = by_lobe.rename(columns={"subject": "sub"}).assign(roi=lambda d: "B-" + d["lobe"])
    rows = []
    for b in ("alpha", "high_gamma"):
        by_lobe[f"dlong_{b}"] = by_lobe[f"r1long_{b}"] - by_lobe[f"r1short_{b}"]
        by_lobe[f"d12_{b}"] = by_lobe[f"r1_{b}"] - by_lobe[f"r2_{b}"]
        rows += [fc.roi_stats(by_lobe, f"{m}_{b}").assign(measure=f"{m}_{b}") for m in ("r1", "r2", "dlong", "d12")]
    carry_stats = pd.concat(rows)
    carry_stats.to_csv(join(tdir, "carryover_stats.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n[variance components, % of single-event variance]\n",
          (comps.pivot_table(index=["band", "term"], columns="lobe", values="share") * 100)[lobes].round(2).to_string())
    print("\n[prevalence, all electrodes]\n", prevalence.round(3).to_string())
    print("\n[alpha-hg r across electrodes, subjects' mean]\n", coupling[["measure", "lobe", "n_subjects", "r", "q"]].round(3).to_string(index=False))
    print("\n[noise ceilings]\n", ceilings.round(3).to_string())
    print("\n[carry-over]\n", carry_stats[["measure", "roi", "n_subjects", "mean", "sem", "q"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
