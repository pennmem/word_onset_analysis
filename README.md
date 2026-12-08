# word_onset_analysis

Word-onset spectral power and phase connectivity in human intracranial EEG,
across 12 ROIs (used in Burke et. al. 2013), from the Penn Computational Memory Lab free-recall
datasets (FR1 / catFR1 / pyFR).

The contrast used is **`word_on`**: activity while a word is on
the screen (0–600 ms after onset) versus the blank inter-stimulus interval
before it (−700 to −100 ms), for the same events. 
---

## Requirements

Python ≥ 3.11 and `pip install -r requirements.txt`. Two of the pins come
from GitHub rather than PyPI: `ptsa` (needs a C++ compiler and FFTW —
`brew install fftw` on macOS, then `CPPFLAGS=-I$(brew --prefix fftw)/include
LDFLAGS=-L$(brew --prefix fftw)/lib pip install ...`) and `bidsreader`, CML's
reader for the BIDS exports of its datasets.

## Data

Everything is read from the lab's public BIDS datasets on OpenNeuro
(FR1 `ds004789`, catFR1 `ds004809`, pyFR `ds004865`); nothing needs the lab
cluster. `cml_data.py` lists a dataset on S3 and downloads what a session needs
on first use — events / channel / electrode tables (~1 MB) and, for the
compute stages, the bipolar recording (300–700 MB per session) — into
`config.yaml paths.bids_cache` (default `~/scratch/word_onset_analysis/bids_data`;
`CML_BIDS_CACHE` overrides). Files are never re-downloaded.
You are asked once per run before anything is fetched; set
`CML_AUTO_APPROVE=1` for unattended runs.

Not every rhino session is on OpenNeuro yet (as of 2026-09: FR1 149/153 of the
original subjects, catFR1 31/33, pyFR 42/80). The session list is whatever
OpenNeuro lists, so the cohort grows as the release is updated.

## To run

```bash
caffeinate -is snakemake                    # everything: compute -> plot stages -> paper/draft2.pdf + simulation composites
caffeinate -is snakemake paper              # real data only (or: simulations)
snakemake --config smokescreen=true         # plot stages on 40 random subjects of the existing cache -> *.smokescreen
snakemake -n                                # dry run
```

Cores and per-rule threads: `profiles/default/config.yaml` (loaded automatically; `cores: 10`, compute 6 workers,
R model fits 3 each). Mac sleep stretches long runs, hence `caffeinate`.

Order (Snakefile), for the real data and every simulation tag (`config.yaml simulations`):
1. `compute`: `run_streamed.sh` lists the sessions, then per batch of 10 subjects downloads the bipolar EEG, runs the
   data check + events (`prepare_sessions.py`) and `compute.py` for every tag, and deletes the raw EEG (resumable per tag:
   `<scratch>/logs/stream_done_<tag>.txt`).
2. plot stages per tag: `power` (plot_boxplots.py) -> `timing` (plot_timing.py, 200 random electrode halves) -> `sites`
   (plot_study_figure.py); `variance` and `recall` (plot_variance_structure.py + mixed_models.R); `variability`.
3. `paper`: copies `config.yaml paper_figures` into `paper/img/`, compiles `paper/draft2.tex`; `simulations`:
   `plot_sim_summary.py`, one composite per paper analysis -> `figures/simulations/`.

Per-session results are cached on the file existing (and compute.py's VERSION), **not** on the settings that produced
them: after changing anything upstream (band, notch, buffers, windows) bump VERSION or delete the cache, and move the
`stream_done_<tag>.txt` files aside. Fig. 6's word features read SUBTLEX-US from `paths.word_norms` (outside the repo).
Sessions whose mains harmonics exceed 5x their neighbours are excluded (`max_line_harmonic_ratio`).

Simulations (`--simulation-tag`, config/simulation_config.yaml) keep each real session's montage and events and
replace only the signal, so they exercise the whole real pipeline.

---

## Defaults

| parameter | value | note |
|---|---|---|
| `resample_hz` | 500 | Nyquist 250 Hz |
| `min_sample_rate_hz` | 499 | sessions below this are excluded upstream |
| `bands.high_gamma` | 70–150 Hz | 10 Hz Hilbert sub-bands, each over its word-off mean |
| `bands.alpha` | 8–13 Hz | multitaper (`mt_bandwidth` 2) |
| `notch_harmonics_up_to_hz` | null | mains fundamental only (as riley-thesis); data_check records harmonic peaks |
| `real_data_buffer_ms` | 50 | real EEG around each window (riley-thesis), cropped before estimation |

---

## Layout

```
Snakefile                   the pipeline (above); profiles/default/config.yaml: cores
run_streamed.sh             batched download -> data check + events -> compute.py per tag -> delete raw EEG
prepare_sessions.py         session list, data check, events
data_check.py               per-session validation -> sess_list_df_data_check.json
load_events.py              word_on events (+ PRE_WORD copies, recall flags)
compute.py                  per session, one load: alpha (multitaper) and high-gamma (Hilbert sub-bands, + per-event
                            envelopes) power pickles
simulate_eeg.py             synthetic EEG for the bias checks (null, response null, equal, strong)
plot_boxplots.py            high-gamma Δ word table per region (Fig. 2A)
plot_timing.py              Figs. 2A-B, 4, 5, S2-S5: waveforms, latency lags, connectivity, ISI and previous-event effects
plot_study_figure.py        Figs. 1B-C, 2C-D: coverage, example, site maps
plot_variance_structure.py  Figs. 3, 6, S1B: variance components, recall model, carry-over; every figure's event rules
mixed_models.R              lme4 fits for the variance and recall models
plot_variability.py         Fig. S1A: electrode test-retest
plot_latency.py             responsive electrodes, per-event envelope, half-maximum
plot_sim_summary.py         the simulations side by side, one composite per paper analysis

fc_comparison_functions.py  clip loading, session lists + parallel runner, region mapping, ROI stats and panels
helper.py                   BIDS EEG / electrode loading, resample + notch, regionalisation
recover_labels.py           recovered electrode labels (used on every pickle load)
cml_data.py                 OpenNeuro listing / download / cache
misc.py  project_paths.py   pickles, config constants
config/config.yaml          all tunable parameters + the paper's figure map
```
