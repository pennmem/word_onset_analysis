"""plot_latency.py -- shared high-gamma helpers for the latency analyses (plot_variance_structure.xcorr_latency,
plot_timing.py): the responsive test, the smoothed per-event envelope and the half-maximum of a curve (the anchor of
the cross-correlation latency).

  responsive  per-event power, word on (0-600 ms) > word off: one-sided Welch t, BH-FDR over the session's
              electrodes, q < .05
  response    per-event envelope minus the electrode's word-off mean, smoothed (SMOOTH_MS)
  half_max    first time a curve reaches half its peak within PEAK_WIN_MS
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

import fc_comparison_functions as fc

PEAK_WIN_MS = fc.PREPOST_SPEC["word_on"]["post_win"]   # the word-on window of every power measure (0-600 ms)
SMOOTH_MS = 30


def responsive(p: dict, alternative: str = "greater") -> np.ndarray:
    """(C,) word on > word off per-trial power ("less": word on < word off): one-sided Welch t, BH-FDR within
    session, q < .05."""
    pow_off, pow_on = np.asarray(p["trial_pow_lo"], float), np.asarray(p["trial_pow_hi"], float)
    _, pvals = ttest_ind(pow_on, pow_off, axis=0, equal_var=False, alternative=alternative, nan_policy="omit")
    finite = np.isfinite(pvals)
    resp = np.zeros(len(pvals), bool)
    if finite.any():
        resp[finite] = multipletests(pvals[finite], method="fdr_bh")[0]
    return resp


def response(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-trial high-gamma envelope minus each electrode's word-off mean, smoothed
    (SMOOTH_MS, edge-padded: no dip at the ends): (E, C, T), and times (T,)."""
    step = float(p["env_step_ms"])
    x = np.asarray(p["env_hi"], float) - np.nanmean(np.asarray(p["env_lo"], float), axis=(0, 2))[:, None]
    x = uniform_filter1d(x, max(1, int(round(SMOOTH_MS / step))), axis=-1, mode="nearest")
    return x, p["env_hi_t0_ms"] + step * (np.arange(x.shape[-1]) + 0.5)


def half_max(c: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(latency, peak) along the last axis within PEAK_WIN_MS: latency = first time the
    curve reaches half its peak; NaN where the peak is <= 0."""
    in_win = (times >= PEAK_WIN_MS[0]) & (times < PEAK_WIN_MS[1])
    c, t = c[..., in_win], times[in_win]
    peak = c.max(-1)
    lat = t[np.argmax(c >= peak[..., None] / 2, -1)]
    return np.where(peak > 0, lat, np.nan), peak
