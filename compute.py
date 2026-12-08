"""compute.py -- single-pass per-session compute: load each session's EEG once,
write the power pickles the plot stages read.

Per session the word-off (PRE_WORD, -700..-100 ms) and word-on (WORD; loaded 0..1000 ms, power 0..600 ms)
clips are loaded once (fc.load_prepost), each widened by `real_data_buffer_ms` of real data:

  power      alpha: multitaper over 8-13 Hz           -> <save_root>/word_on/power/alpha/
             high gamma: Hilbert in 10 Hz sub-bands 70-150 Hz, each normalized by
             its word-off mean, then averaged (broadband HFA with every frequency
             weighted equally)                          -> word_on/power/high_gamma/
             with per-trial envelopes at 10 ms for latency analyses

Every power pickle also keeps per-trial power and each word's preceding blank
(ms since the previous word's offset; NaN for a list's first word), for the
ISI analyses.

    python compute.py [--n-subjects K] [--workers N] [--simulation-tag TAG]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import fc_comparison_functions as fc
import helper


def power_dir(root: str, beh: str, band: str) -> Path:
    return Path(root) / beh / "power" / band


def band_power(seg: np.ndarray, sf: float, fmin: float, fmax: float, bandwidth: float) -> np.ndarray:
    """(E, C) multitaper power averaged over [fmin, fmax]."""
    from mne.time_frequency import psd_array_multitaper
    psds, _ = psd_array_multitaper(seg, sf, fmin=fmin, fmax=fmax, bandwidth=bandwidth, adaptive=False,
                                   low_bias=False, normalization="full", verbose=False)
    return np.asarray(psds).mean(-1)


BEH = "word_on"
HG_SUBBANDS = [(f, f + 10) for f in range(70, 150, 10)]
ENV_STEP_MS = 10          # stored per-trial high-gamma envelope resolution
VERSION = "single_pass_9"   # 2: envelopes float32 (float16 overflowed); 5: word-on clip 0-1000 ms;
#                            9: notch only the subject's own mains harmonics (US: 120 Hz; was 100, 120, 150 Hz)


def _crop(eeg: Any, win: tuple[float, float]) -> np.ndarray:
    t = np.asarray(eeg.time, float)
    return np.asarray(eeg.data, float)[..., (t >= win[0]) & (t < win[1])]


def _blank_before(events: pd.DataFrame) -> np.ndarray:
    """ms from the previous word's offset to each word's onset (same list), NaN for the first."""
    timing = events[["trial", "onset", "duration"]].astype(float)
    prev_off = (timing["onset"] + timing["duration"]).groupby(timing["trial"]).shift(1)
    return ((timing["onset"] - prev_off) * 1000).to_numpy()


def _cohens_d(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Per-channel Cohen's d (hi vs lo trials) over the trial axis; (E, C) -> (C,)."""
    return np.asarray(helper.cohens_d(hi, lo), float).reshape(hi.shape[1:])


def hg_envelope(x: np.ndarray, sf: float, n_buf: int) -> list[np.ndarray]:
    """(E, C, T) sub-band Hilbert power, buffer cropped, NOT yet normalized:
    list of per-sub-band arrays."""
    subband_pow = []
    for lo, hi in HG_SUBBANDS:
        analytic = fc.band_analytic(x, sf, lo, hi)
        subband_pow.append((np.abs(analytic) ** 2)[..., n_buf:analytic.shape[-1] - n_buf])
    return subband_pow


def run_session(dfrow: pd.Series, save_root: str, root_dir: str,
                simulation_tag: str | None = None) -> str:
    fc.root_dir = helper.root_dir = root_dir
    sid = fc.ftag(dfrow)
    power_paths = {b: power_dir(save_root, BEH, b) / f"{sid}_power.pkl" for b in ("alpha", "high_gamma")}
    if all(p.exists() for p in power_paths.values()) and \
            fc.load_pickle(str(power_paths["high_gamma"])).get("version") == VERSION:   # written last
        return f"{sid}: cached"

    ev = fc.load_events(dfrow, BEH)
    if ev is None:
        return f"{sid}: no events"
    pairs = helper.get_pairs(dfrow)
    reg_full = np.asarray(helper.regionalize_electrodes_by_type(pairs), dtype=object)
    labels = pairs["label"].astype(str).to_numpy()
    meta = {"sid": (dfrow["sub"], dfrow["exp"], int(dfrow["sess"])), "reg_full": reg_full,
            "version": VERSION, "buffer_ms": fc.REAL_DATA_BUFFER_MS,
            "notch_harmonics_up_to_hz": fc.NOTCH_HARMONICS_UP_TO_HZ, "simulation_tag": simulation_tag}

    prepost = fc.PREPOST_SPEC[BEH]
    pre_win, post_win = tuple(prepost["pre_win"]), tuple(prepost["post_win"])
    pre_eeg, post_eeg = fc.load_prepost(dfrow, BEH, ev, fc.REAL_DATA_BUFFER_MS, simulation_tag)
    sf = float(post_eeg.samplerate)
    n_buf = int(round(fc.REAL_DATA_BUFFER_MS * sf / 1000.0))
    word_ev = ev[np.asarray(ev.attrs["mask"], bool)].reset_index(drop=True)
    seg_lo, seg_hi = fc.equalize_time_length(_crop(pre_eeg, pre_win), _crop(post_eeg, post_win))
    trial_info = {"labels": labels, "n_hi": len(seg_hi),
                  "blank_ms_hi": _blank_before(word_ev)[np.asarray(post_eeg.event, int)]}

    def save(band, p_lo, p_hi, extra):
        out = {**meta, **trial_info, "cohens_d": _cohens_d(p_hi, p_lo),
               "trial_pow_lo": p_lo.astype(np.float32), "trial_pow_hi": p_hi.astype(np.float32), **extra}
        os.makedirs(power_paths[band].parent, exist_ok=True)
        fc.save_pickle(str(power_paths[band]), out)

    bw = fc.MT_BANDWIDTH
    save("alpha", band_power(seg_lo, sf, *fc.bands["alpha"], bw), band_power(seg_hi, sf, *fc.bands["alpha"], bw), {})

    # high gamma: each sub-band / its word-off mean (per channel), then averaged
    t_pre = np.asarray(pre_eeg.time, float)[n_buf:len(pre_eeg.time) - n_buf]
    t_post = np.asarray(post_eeg.time, float)[n_buf:len(post_eeg.time) - n_buf]
    in_pre = (t_pre >= pre_win[0]) & (t_pre < pre_win[1])
    sub_pre, sub_post = hg_envelope(np.asarray(pre_eeg.data, float), sf, n_buf), \
        hg_envelope(np.asarray(post_eeg.data, float), sf, n_buf)
    baseline = [np.nanmean(sub[..., in_pre], axis=(0, 2), keepdims=True) for sub in sub_pre]
    env_pre = np.mean([sub / base for sub, base in zip(sub_pre, baseline)], axis=0)[..., in_pre]
    env_post = np.mean([sub / base for sub, base in zip(sub_post, baseline)], axis=0)
    in_post = (t_post >= post_win[0]) & (t_post < post_win[1])
    p_lo, p_hi = env_pre.mean(-1), env_post[..., in_post].mean(-1)
    env_step = int(round(ENV_STEP_MS * sf / 1000.0))
    downsample = lambda env: env[..., :env.shape[-1] // env_step * env_step].reshape(*env.shape[:2], -1, env_step).mean(-1).astype(np.float32)
    save("high_gamma", p_lo, p_hi,
         {"env_step_ms": ENV_STEP_MS,
          "env_lo": downsample(env_pre), "env_lo_t0_ms": float(t_pre[in_pre][0]),
          "env_hi": downsample(env_post), "env_hi_t0_ms": float(t_post[0])})
    return f"{sid}: {len(labels)} elec, {len(seg_lo)}+{len(seg_hi)} events"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    fc.add_common_args(parser)
    args = parser.parse_args()
    root_dir, save_root = fc.resolve_roots(args)
    print(f"[setup] buffer {fc.REAL_DATA_BUFFER_MS} ms, notch harmonics up to "
          f"{fc.NOTCH_HARMONICS_UP_TO_HZ} Hz, version {VERSION}")
    fc.run_compute_stage(run_session, desc="compute", root_dir_=root_dir,
                         n_sessions=args.n_sessions, n_subjects=args.n_subjects, subjects=args.subjects, workers=args.workers,
                         save_root=save_root, root_dir=root_dir, simulation_tag=args.simulation_tag)


if __name__ == "__main__":
    main()
